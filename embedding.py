"""Embedding tables read from the model file on demand instead of held in memory: Raon-1 mini's BF16 token embedding,
and affine-quantized tables (Qwen4 MoE's token embedding and n-gram PLE tables, adapters/qwen4.py)."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import mlx.core as mx
import mlx.nn as nn

from store import safetensors_headers


class DiskEmbedding:
    """The token embedding read from the package file on demand instead of held in memory (Raon-1 mini: 259,840 x 2,560
    bf16 = 1.24 GiB, of which a request uses a few rows). The rows are the file's bytes, so outputs are unchanged."""

    def __init__(self, pkg, name="model.embed_tokens.weight"):
        for f, n, head in safetensors_headers(pkg):
            if name in head:
                v = head[name]
                if v["dtype"] != "BF16":
                    raise ValueError(f"{name}: {v['dtype']}, expected BF16")
                self.rows = np.memmap(f, dtype=np.uint16, mode="r", offset=8 + n + v["data_offsets"][0],
                                      shape=tuple(v["shape"]))
                # Optional: keep the same bytes on the GPU so a pending token id can index them without a host read.
                self.table = None
                if os.environ.get("RAON_GPU_EMBEDDING", "0") == "1":
                    self.table = mx.array(np.asarray(self.rows)).view(mx.bfloat16)
                    mx.eval(self.table)
                return
        raise ValueError(f"{name} not found in {pkg}")

    def __call__(self, ids):
        if self.table is not None:
            idx = ids if isinstance(ids, mx.array) else mx.array(np.array(ids))
            return self.table[idx.reshape(-1)].reshape(*idx.shape, self.rows.shape[1])
        idx = np.array(ids)  # token ids are known on the CPU here (prompt, sampled token, draft block)
        return mx.array(self.rows[idx.reshape(-1)]).view(mx.bfloat16).reshape(*idx.shape, self.rows.shape[1])


def use_disk_embedding(model, pkg):
    """Replace the model's embedding table by DiskEmbedding (before anything evaluates the weights)."""
    emb = model.model.embed_tokens
    if getattr(model.args, "tie_word_embeddings", False):
        return False  # the table is also the output head
    disk = DiskEmbedding(pkg)
    if tuple(disk.rows.shape) != tuple(emb.weight.shape):
        raise ValueError(f"embedding shape {disk.rows.shape} != {emb.weight.shape}")
    model.model.embed_tokens = _EmbedModule(disk)
    return True


def tensor_index(pkg):
    """name -> (file, data offset, shape, dtype) of every tensor in the package's safetensors."""
    return {k: (f, 8 + n + v["data_offsets"][0], tuple(v["shape"]), v["dtype"])
            for f, n, head in safetensors_headers(pkg) for k, v in head.items() if k != "__metadata__"}


class DiskQuantizedTable:
    """The rows of an affine-quantized table (weight U32, scales and biases BF16) memory-mapped from the package file.
    `like` is the model's QuantizedEmbedding it replaces (shapes and quantization are checked against it)."""

    def __init__(self, index, name, like):
        self.parts = []
        for kind, dtype in (("weight", "U32"), ("scales", "BF16"), ("biases", "BF16")):
            if f"{name}.{kind}" not in index:
                raise ValueError(f"{name}.{kind} not found in the package")
            f, offset, shape, dt = index[f"{name}.{kind}"]
            if dt != dtype or kind not in like or tuple(like[kind].shape) != shape:
                raise ValueError(f"{name}.{kind}: {dt} {list(shape)} in the file, not as the model's table")
            self.parts.append(np.memmap(f, dtype=np.uint32 if dt == "U32" else np.uint16, mode="r", offset=offset,
                                        shape=shape))
        self.group_size, self.bits, self.mode = like.group_size, like.bits, getattr(like, "mode", "affine")
        self.dim = self.parts[0].shape[1] * 32 // self.bits


READ_THREADS = 16  # quantized table rows: parallel reads (the page faults of rows not in the OS cache wait on the SSD)
READ_PIECE = 1024  # rows per read task
_pool = None


def read_rows(requests):
    """[(DiskQuantizedTable, flat index array)] -> the [weight, scales, biases] rows of each, as numpy arrays. One task
    per tensor and piece of READ_PIECE rows, run on READ_THREADS threads: 8,192 rows of 16 tables not in the OS cache
    take about 2 s instead of 15 s one by one."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(READ_THREADS)
    tasks = [(p, idx[a:a + READ_PIECE]) for t, idx in requests for p in t.parts
             for a in range(0, max(len(idx), 1), READ_PIECE)]
    got = iter(_pool.map(lambda job: job[0][job[1]], tasks))
    return [[np.concatenate([next(got) for _ in range(0, max(len(idx), 1), READ_PIECE)]) for _ in t.parts]
            for t, idx in requests]


def dequantize_rows(table, rows):
    """QuantizedEmbedding's output from (weight, scales, biases) rows; rows of several tables of the same quantization
    joined along the last axis give their outputs joined the same way (each group of values is dequantized alone)."""
    w, s, b = rows
    return mx.dequantize(mx.array(w), mx.array(s).view(mx.bfloat16), mx.array(b).view(mx.bfloat16),
                         table.group_size, table.bits, mode=table.mode)


class DiskQuantizedEmbedding:
    """A QuantizedEmbedding read from the package file: the rows of the token ids (known on the host) are read and
    dequantized as the module would, so the outputs are the same bits."""

    def __init__(self, index, name, like):
        self.table = DiskQuantizedTable(index, name, like)

    def __call__(self, ids):
        idx = np.array(ids)
        rows = read_rows([(self.table, idx.reshape(-1))])[0]
        return dequantize_rows(self.table, rows).reshape(*idx.shape, self.table.dim)


class _EmbedModule(nn.Module):
    def __init__(self, disk):
        super().__init__()
        object.__setattr__(self, "_disk", disk)  # not a parameter: nothing evaluates or copies the table

    def __call__(self, ids):
        return self._disk(ids)
