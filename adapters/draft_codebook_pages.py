"""Load lossless BF16 draft codebooks and gather selected rows in Metal."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

_NAMES = ("predecessor", "successor")
_SHAPE = (259840, 256)

_PACK = """
inline bfloat16_t load_coeff(const device uchar* values, const device uint* offsets,
                             const device ushort* mask, uint token, uint channel) {
    const uint block = channel >> 5, j = channel & 31u;
    const uint modes = mask[token];
    const uint mode = (modes >> (block * 2)) & 3u;
    const uint width = mode == 3u ? 8u : (mode + 2u);
    const uint lower = modes & ((1u << (block * 2)) - 1u);
    const uint lows = popcount(lower & 0x5555u);
    const uint highs = popcount((lower >> 1) & 0x5555u);
    const uint raw = popcount(lower & (lower >> 1) & 0x5555u);
    const uint start = offsets[token] + 41u * block + 4u * lows + 8u * highs + 12u * raw;
    const uint bits = j * width, shift = bits & 7u;
    const uint pos = start + 33u + (bits >> 3);
    uint word = uint(values[pos]);
    if (shift + width > 8u) word |= uint(values[pos + 1u]) << 8;
    const uint exponent = uint(values[start]) + ((word >> shift) & ((1u << width) - 1u));
    const uint sign_mantissa = uint(values[start + 1 + j]);
    const ushort bf = ushort(((sign_mantissa & 128u) << 8) | (exponent << 7) | (sign_mantissa & 127u));
    return as_type<bfloat16_t>(bf);
}
"""


_GATHER = """
const uint row = thread_position_in_grid.y;
const uint channel = thread_position_in_grid.x;
output[row * 256 + channel] = load_coeff(values, offsets, modes, tokens[row], channel);
"""


@lru_cache(maxsize=1)
def _gather_kernel():
    return mx.fast.metal_kernel(
        name="raon_packed_codebook_gather", source=_GATHER, header=_PACK,
        input_names=["values", "offsets", "modes", "tokens"], output_names=["output"],
    )


class PackedCodebook:
    def __init__(self, data, offsets, modes):
        self.buffers = (data, offsets, modes)

    def __getitem__(self, tokens):
        rows, = _gather_kernel()(
            inputs=[*self.buffers, tokens.astype(mx.uint32).reshape(-1)],
            grid=(256, tokens.size, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*tokens.shape, 256)], output_dtypes=[mx.bfloat16],
        )
        return rows


def _mapped_codebook(directory, name):
    data = np.memmap(directory / f"{name}.bin", dtype=np.uint8, mode="r")
    offsets = np.memmap(directory / f"{name}.offsets", dtype=np.uint32, mode="r")
    modes = np.memmap(directory / f"{name}.modes", dtype=np.uint16, mode="r")
    if offsets.shape != (_SHAPE[0],) or modes.shape != offsets.shape:
        raise ValueError(f"invalid {name} codebook index shape: {directory}")
    widths = np.array([2, 3, 4, 8], np.uint32)
    offset = 0
    for start in range(0, len(offsets), 4096):
        entries = modes[start:start + 4096]
        block_modes = (entries[:, None] >> (2 * np.arange(8, dtype=np.uint16))) & 3
        row_sizes = (33 + 4 * widths[block_modes]).sum(axis=1)
        expected = offset + np.cumsum(row_sizes) - row_sizes
        if not np.array_equal(expected, offsets[start:start + len(entries)]):
            raise ValueError(f"invalid {name} codebook offsets: {directory}")
        offset += int(row_sizes.sum())
    if offset != data.size:
        raise ValueError(f"invalid {name} codebook payload size: {directory}")
    return data, offsets, modes


def load_packed_codebooks(draft, directory):
    """Check model identity and bounds before replacing the resident tables."""
    directory = Path(directory)
    manifest = json.loads((directory / "verification.json").read_text())
    if not isinstance(manifest, dict) or set(manifest) != set(_NAMES):
        raise ValueError(f"invalid packed draft codebook manifest: {directory}")
    names = tuple(f"candidate_selector.{name}_codebook" for name in _NAMES)
    mapped = []
    for name, key in zip(_NAMES, names, strict=True):
        original = draft.W(key)
        if original.dtype != mx.bfloat16 or original.shape != _SHAPE:
            raise ValueError(f"unsupported {name} draft codebook")
        bits = np.array(original.view(mx.uint16), copy=False)
        digest = sha256(memoryview(bits).cast("B")).hexdigest()
        del bits, original
        entry = manifest[name]
        if not isinstance(entry, dict) or digest != entry.get("source_bits_sha256"):
            raise ValueError(f"{name} packed codebook belongs to a different draft checkpoint")
        arrays = _mapped_codebook(directory, name)
        packed_hash = sha256()
        for array in arrays:
            packed_hash.update(memoryview(array).cast("B"))
        if packed_hash.hexdigest() != entry.get("packed_sha256"):
            raise ValueError(f"{name} packed codebook checksum mismatch: {directory}")
        mapped.append(arrays)

    for key in names:
        del draft.w[key]
    mx.clear_cache()
    books = tuple(PackedCodebook(*(mx.array(a) for a in arrays)) for arrays in mapped)
    mx.eval([book.buffers for book in books])
    for key, book in zip(names, books, strict=True):
        draft.w[key] = book
