#!/usr/bin/env python3
"""Repack the pinned Raon-1 mini MXFP8 output weights without requantization."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

SHARD = "model-00001-of-00004.safetensors"
SHARD_SHA256 = "570795b64521af96719c7ed18cb50fa30a5f649743f943df92890793d02fc047"
VOCABULARY = 259840

ORDER = np.array([
    60, 32, 44, 64, 79, 2, 54, 46, 19, 16, 68, 75, 66, 23, 12, 28,
    63, 52, 5, 49, 62, 78, 48, 25, 14, 29, 67, 76, 3, 13, 69, 53,
    34, 8, 24, 65, 59, 21, 20, 56, 22, 58, 4, 18, 9, 1, 50, 57,
    51, 26, 73, 40, 39, 47, 38, 72, 45, 6, 43, 61, 7, 74, 42, 70,
    36, 0, 31, 77, 30, 10, 35, 15, 71, 55, 37, 33, 11, 17, 27, 41,
], dtype=np.uint16)


def pack(model_path, output):
    shard = model_path / SHARD
    with shard.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHARD_SHA256:
            raise ValueError("The partitioned head requires the pinned Raon-1 mini MLX checkpoint")
        file.seek(0)
        length, = struct.unpack("<Q", file.read(8))
        source = json.loads(file.read(length))

    def tensor(name, dtype, shape):
        start, end = source[name]["data_offsets"]
        if end - start != np.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError(f"Unexpected tensor size for {name}")
        return np.memmap(shard, dtype, "r", length + 8 + start, shape)

    n = VOCABULARY
    weight = tensor("lm_head.weight", "<u4", (n, 80, 8))
    scales = tensor("lm_head.scales", "u1", (n, 80))
    entries = {
        "prefix_weight": ("U32", (n, 512), "<u4"),
        "tail_weight": ("U32", (n, 128), "<u4"),
        "prefix_scale": ("U8", (n, 64), "u1"),
        "tail_scale": ("U8", (n, 16), "u1"),
        "inverse": ("U16", (80,), "<u2"),
        "order": ("U16", (80,), "<u2"),
        "norms": ("F32", (n,), "<f4"),
    }
    metadata = {}
    size = 0
    for field, (kind, shape, dtype) in entries.items():
        count = int(np.prod(shape)) * np.dtype(dtype).itemsize
        metadata[field] = dict(dtype=kind, shape=shape, data_offsets=[size, size + count])
        size += count
    header = json.dumps(metadata, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    data_start = 8 + len(header)
    with output.open("xb") as file:
        file.write(struct.pack("<Q", len(header)))
        file.write(header)
        file.truncate(data_start + size)
    packed = {
        field: np.memmap(output, dtype, "r+", data_start + metadata[field]["data_offsets"][0], shape)
        for field, (_, shape, dtype) in entries.items()
    }
    inverse = np.argsort(ORDER)
    packed["inverse"][:] = inverse
    packed["order"][:] = ORDER
    codes = np.arange(256)
    exponent, fraction = (codes >> 3) & 15, codes & 7
    magnitudes = np.where(exponent == 0, fraction * 2.0**-9, (1 + fraction / 8.0) * np.exp2(exponent - 7))
    magnitudes[(exponent == 15) & (fraction == 7)] = np.nan
    for start in range(0, n, 4096):
        stop = min(start + 4096, n)
        first = np.ascontiguousarray(weight[start:stop, ORDER[:64]])
        tail = np.ascontiguousarray(weight[start:stop, ORDER[64:]])
        first_scale, tail_scale = scales[start:stop, ORDER[:64]], scales[start:stop, ORDER[64:]]
        packed["prefix_weight"][start:stop] = first.reshape(-1, 512)
        packed["tail_weight"][start:stop] = tail.reshape(-1, 128)
        packed["prefix_scale"][start:stop] = first_scale
        packed["tail_scale"][start:stop] = tail_scale
        values = magnitudes[tail.view("u1")] * np.exp2(tail_scale.astype(np.float64) - 127)[:, :, None]
        norms = np.sqrt(np.square(values).sum(axis=(1, 2)))
        if (not np.isfinite(norms).all()
                or not np.array_equal(np.concatenate((first, tail), axis=1)[:, inverse], weight[start:stop])
                or not np.array_equal(np.concatenate((first_scale, tail_scale), axis=1)[:, inverse], scales[start:stop])):
            raise ValueError(f"Output weight verification failed at token {start}")
        packed["norms"][start:stop] = np.nextafter(norms.astype(np.float32), np.float32(np.inf))
    for tensor_data in packed.values():
        tensor_data.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to the pinned Raon-1 mini MLX checkpoint")
    parser.add_argument("output", type=Path, help="new Safetensors file for the partitioned output head")
    args = parser.parse_args()
    pack(args.model, args.output)
