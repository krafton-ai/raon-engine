"""Lossless MXFP8 output layout for the pinned Raon-1 mini checkpoint."""
import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

_SHADER_DIR = Path(__file__).resolve().parents[1] / "native" / "partitioned_head"
_PACKED_SHA256 = "dc261e7b54df084e16f43d7b3d8f61f29cb28ece1de9707a7e9635b640cacbb1"
_VOCABULARY = 259840
_HIDDEN = 2560
_WIDE_TILES = {16: (4, 2), 24: (2, 4)}


class PartitionedHead(nn.Module):
    def __init__(self, path, package):
        super().__init__()
        with Path(path).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != _PACKED_SHA256:
                raise ValueError("The partitioned Metal head requires weights made by tools/pack_partitioned_head.py")
        try:
            from adapters._partitioned_head import CompactHead
        except ImportError as exc:
            raise RuntimeError("Build the partitioned Metal head with native/partitioned_head/build.sh") from exc

        data = mx.load(str(path))
        self.prefix, self.prefix_scale = data["prefix_weight"], data["prefix_scale"]
        self.tail, self.tail_scale = data["tail_weight"], data["tail_scale"]
        self.inverse, self.order, self.norms = data["inverse"], data["order"], data["norms"]
        mx.eval(self.parameters())
        self.projection = CompactHead((_SHADER_DIR / "projection.metal").read_text())
        self.header = "#define METAL_FUNC inline\n" + package["_MLX_QMV_SRC"] + package["_MR_SRC"]
        self.exact = self._exact_kernel("exact")
        self.exact_tiled = self._exact_kernel("exact_tiled")

    def _exact_kernel(self, layout):
        return mx.fast.metal_kernel(
            name=f"raon_partitioned_mxfp8_{layout}", source=(_SHADER_DIR / f"{layout}.metal").read_text(),
            header=self.header, input_names=["input", "prefix_weight", "prefix_scale",
                                             "tail_weight", "tail_scale", "inverse"],
            output_names=["result"],
        )

    def score(self, hidden, hints):
        return self.projection.score(
            mx.contiguous(hidden.reshape(-1, _HIDDEN)), self.prefix, self.prefix_scale,
            self.tail, self.tail_scale, self.norms, self.order, hints,
        )

    def candidate_weights(self, ids):
        def restore(prefix, tail, group_size, width):
            first = prefix[ids].reshape(-1, 64, group_size)
            rest = tail[ids].reshape(-1, 16, group_size)
            return mx.take(mx.concatenate((first, rest), axis=1), self.inverse, axis=1).reshape(-1, width)

        return restore(self.prefix, self.tail, 8, 640), restore(self.prefix_scale, self.tail_scale, 1, 80)

    def __call__(self, hidden, *, verify=False):
        rows = hidden.size // _HIDDEN
        x = hidden.reshape(rows, _HIDDEN)
        if hidden.dtype == mx.bfloat16 and (1 <= rows <= 8 or (verify and 10 <= rows <= 24)):
            kernel = self.exact
            columns, groups = 1, 4
            template = [("Rows", rows)]
            if verify and rows in _WIDE_TILES:
                columns, groups = _WIDE_TILES[rows]
                kernel = self.exact_tiled
                template.extend([("Results", columns), ("Groups", groups)])
            result, = kernel(
                inputs=[x, self.prefix, self.prefix_scale, self.tail, self.tail_scale, self.inverse],
                template=template, grid=(_VOCABULARY * 32 // columns, 1, 1), threadgroup=(groups * 32, 1, 1),
                output_shapes=[(rows, _VOCABULARY)], output_dtypes=[hidden.dtype],
            )
        else:
            # Rebuild canonical weights in blocks. Keep prefill logits lazy, since the body can discard them.
            blocks = []
            for start in range(0, _VOCABULARY, 8192):
                ids = mx.arange(start, min(start + 8192, _VOCABULARY), dtype=mx.uint32)
                weight, scales = self.candidate_weights(ids)
                block = mx.quantized_matmul(x, weight, scales, transpose=True, group_size=32, bits=8, mode="mxfp8")
                if rows <= 24:
                    mx.eval(block)
                blocks.append(block)
            result = mx.concatenate(blocks, axis=-1)
        return result.reshape(*hidden.shape[:-1], _VOCABULARY)

    def candidate_logits(self, stage, hidden):
        rows = hidden.size // _HIDDEN
        x = hidden.reshape(rows, _HIDDEN)
        scores = mx.quantized_matmul(x, stage.w, stage.s, stage.b, transpose=True,
                                     group_size=64, bits=2, mode="affine")
        ids = stage._select_one(scores).reshape(1, stage.k) if rows == 1 else stage._select_rows(scores, rows, _VOCABULARY)
        result = []
        for row in range(rows):
            candidates = ids[row]
            weight, scales = self.candidate_weights(candidates)
            exact = mx.quantized_matmul(x[row:row + 1], weight, scales, transpose=True,
                                        group_size=32, bits=8, mode="mxfp8")[0]
            if stage.tail:
                logits = mx.minimum(scores[row].astype(exact.dtype), mx.sort(exact)[-64])
            else:
                logits = mx.full((_VOCABULARY,), -mx.inf, dtype=exact.dtype)
            result.append(mx.put_along_axis(logits, candidates.astype(mx.int32), exact, axis=0))
        return mx.stack(result).reshape(*hidden.shape[:-1], _VOCABULARY)


def install_partitioned_head(model, package, path):
    head = PartitionedHead(path, package)
    previous = package["_output_head"]
    model.lm_head = head

    def output(owner, hidden):
        if owner is not model:
            return previous(owner, hidden)
        stage = owner.__dict__.get("_two_stage_head")
        rows = hidden.size // _HIDDEN
        verify = package["_STATE"].verify
        if stage is not None and not verify and rows <= package["_HEAD_MAX_ROWS"]:
            return package["_verify_kernel_try"](
                "partitioned_mxfp8_candidates", (stage.k, rows, hidden.dtype),
                lambda: head.candidate_logits(stage, hidden), lambda: head(hidden),
            )
        return head(hidden, verify=verify)

    package["_output_head"] = output
    if heads := getattr(model, "_two_stage_heads", None):
        for stage in heads.heads.values():
            stage.head = head
    return head
