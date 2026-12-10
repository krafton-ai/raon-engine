"""Expert reads straight from the model package's safetensors, so no second copy of the experts is kept. One expert =
the adapter's pieces (Raon-1 mini: six, up, gate, down codes and scales; affine models: nine, gate, up, down weight,
scales and biases), each a slice of its layer's stacked tensor. Every read
covers whole 16 KiB pages (staging buffer, then the piece is copied into the slot): macOS serves unaligned F_NOCACHE
reads partly through the OS file cache, so the experts would stay cached there."""
import threading
import fcntl, json, os, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

try:
    import _expert_readloop
except ImportError:
    _expert_readloop = None

F_NOCACHE = 48  # macOS fcntl: reads bypass the page cache
ALIGN = 16384


def safetensors_headers(pkg):
    """(file, header length, header) of each model-*.safetensors of the package, in file order."""
    files = sorted(Path(pkg).glob("model-*.safetensors")) or sorted(Path(pkg).glob("model.safetensors"))
    if not files:
        raise FileNotFoundError(f"no model-*.safetensors in {pkg}")
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            yield f, n, json.loads(fh.read(n))


def locate(pkg, adapter):
    """(layer, proj, name) -> (file, offset of expert 0, bytes per expert, shape of one expert, dtype, n_experts)."""
    loc = {}
    for f, n, head in safetensors_headers(pkg):
        for k, v in head.items():
            tid = adapter.expert_tensor_id(k)
            if tid is None or tid[2] == "global_scale":
                continue
            if v["dtype"] not in adapter.DTYPES:
                raise ValueError(f"{k}: unsupported dtype {v['dtype']}")
            start, end = v["data_offsets"]
            loc[tid] = (f, 8 + n + start, (end - start) // v["shape"][0], tuple(v["shape"][1:]), adapter.DTYPES[v["dtype"]],
                        v["shape"][0])
    return loc


def global_scales(pkg, adapter):
    """Per-expert FP32 global scales of gate_up and down, from the package safetensors headers ((None, None) for
    experts without global scales)."""
    gs = {}
    for f, n, head in safetensors_headers(pkg):
        with open(f, "rb") as fh:
            for k, v in head.items():
                tid = adapter.expert_tensor_id(k)
                if tid is not None and tid[2] == "global_scale":
                    fh.seek(8 + n + v["data_offsets"][0])
                    gs[tid[:2]] = np.frombuffer(fh.read(v["data_offsets"][1] - v["data_offsets"][0]), np.float32).copy()
    return adapter.split_global_scales(gs)


class PackageStore:
    """The experts read from the package's safetensors (see the module docstring)."""

    def __init__(self, pkg, adapter, threads=8):
        loc = locate(pkg, adapter)
        self.keys = adapter.SLOT_KEYS  # the arrays of one expert slot
        self.layers, self.n_experts, self.record_bytes, _ = adapter.record_layout(loc)
        self.row = {l: i for i, l in enumerate(self.layers)}
        self.gs_gate_up, self.gs_down = global_scales(pkg, adapter)
        self.fds, self.size = {}, {}
        for f in sorted({v[0] for v in loc.values()}):
            fd = os.open(f, os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            self.fds[f], self.size[fd] = fd, os.path.getsize(f)
        self.pieces = {l: [(self.fds[loc[(l, p, m)][0]], loc[(l, p, m)][1], loc[(l, p, m)][2], v, half * loc[(l, p, m)][2])
                           for (p, m), (v, half) in adapter.SLOT_PIECES.items()] for l in self.layers}
        self.pool = ThreadPoolExecutor(threads)
        self.tls = threading.local()
        self.n_read = 0
        self._native_plans = {}
        if _expert_readloop is not None:
            for layer, pieces in self.pieces.items():
                try:
                    plan = _expert_readloop.plan([
                        (fd, offset, self.size[fd], size, view, dest)
                        for fd, offset, size, view, dest in pieces
                    ])
                except ValueError:  # an older build that takes six pieces only: the Python reader
                    self._native_plans = {}
                    break
                needed = max(
                    min(-(-(offset + (expert + 1) * size) // ALIGN) * ALIGN, self.size[fd])
                    - (offset + expert * size) // ALIGN * ALIGN
                    for fd, offset, size, _, _ in pieces for expert in range(self.n_experts)
                )
                self._native_plans[layer] = plan, needed

    def _staging(self, needed):
        buf = getattr(self.tls, "buf", None)
        if buf is None or len(buf) < needed:
            raw = np.empty(needed + 2 * ALIGN, np.uint8)
            o = (-raw.ctypes.data) % ALIGN
            buf = self.tls.buf = raw[o:o + needed + ALIGN]
        return buf

    def _read_piece(self, fd, off, mv):
        a = off - off % ALIGN
        b = min(-(-(off + len(mv)) // ALIGN) * ALIGN, self.size[fd])
        buf = self._staging(b - a)
        got = os.preadv(fd, [memoryview(buf[:b - a])], a)
        if got != b - a:
            raise OSError(f"short read at {a}: {got} of {b - a} bytes")
        mv[:] = memoryview(buf[off - a:off - a + len(mv)])

    def submit(self, layer, jobs):
        """jobs: [(expert, [writable byte views, one per slot array])] -> futures (one per piece)."""
        self.n_read += len(jobs)
        return [self.pool.submit(self._read_piece, fd, off0 + e * nb, views[v][at:at + nb])
                for e, views in jobs for fd, off0, nb, v, at in self.pieces[layer]]

    def submit_experts(self, layer, jobs):
        """Queue one task per decode slot and read its pieces with the same worker."""
        self.n_read += len(jobs)
        return [self.pool.submit(self.read_expert, layer, expert, views) for expert, views in jobs]

    def read_expert(self, layer, e, views):
        """Read one expert into its byte views now (in the calling thread): its pieces in turn."""
        if self._native_plans:
            plan, needed = self._native_plans[layer]
            _expert_readloop.read_expert(plan, e, views, self._staging(needed))
            return
        for fd, off0, nb, v, at in self.pieces[layer]:
            self._read_piece(fd, off0 + e * nb, views[v][at:at + nb])

    def close(self):
        self.pool.shutdown(wait=True)
        for fd in self.fds.values():
            os.close(fd)
        self.fds = {}


def byte_views(arrays, i):
    """Writable byte views of row i of the slot arrays (the targets of one expert read), in the adapter's SLOT_KEYS
    order (the order of the dict, see offload.numpy_views)."""
    return [memoryview(a[i]).cast("B") for a in arrays.values()]
