"""The token embedding read from the model file on demand instead of held in memory."""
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
                return
        raise ValueError(f"{name} not found in {pkg}")

    def __call__(self, ids):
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


class _EmbedModule(nn.Module):
    def __init__(self, disk):
        super().__init__()
        object.__setattr__(self, "_disk", disk)  # not a parameter: nothing evaluates or copies the table

    def __call__(self, ids):
        return self._disk(ids)
