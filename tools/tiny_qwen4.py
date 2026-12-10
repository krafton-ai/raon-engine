"""Write a tiny random Qwen4 MoE package for tests: the real tokenizer, chat template and config layout (every kind of
layer, the n-gram PLE layer, QSA with a small key budget, 4-bit affine weights) at a few MB of weights.

    python tools/tiny_qwen4.py --meta <folder with the real package's config.json, tokenizer and chat template> --out <dir>

`--meta` is the small files of mlx-community/Qwen4-35B-A3B-4bit-text (no weights). The outputs are noise: the package
tests loading, caches, prefill and decode, not quality."""
import argparse, json, shutil, sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vendor.mlx_lm_qwen4.qwen4_exp import Model, ModelArgs

SMALL = dict(hidden_size=256, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
             linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
             num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=128,
             hc_lowrank=64, indexer_n_heads=2, indexer_head_dim=64, indexer_budget=64, ngram_vocab_size_base=1024,
             make_ngram_vocab_size_divisible_by=64, split_ngram_parts=4, ple_embed_dim=1024, ple_layer_ids=[2],
             layer_types=["linear_attention"] * 3 + ["full_attention"])
FILES = ("chat_template.jinja", "generation_config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
         "vocab.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta, out = Path(a.meta), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((meta / "config.json").read_text())
    config["text_config"].update(SMALL)
    config["text_config"].pop("mtp", None)
    mx.random.seed(a.seed)
    model = Model(ModelArgs.from_dict(config))
    model.update(tree_map(lambda p: (mx.random.normal(p.shape) * 0.02).astype(mx.bfloat16)
                          if p.dtype in (mx.float32, mx.bfloat16) else p, model.parameters()))
    q = config["quantization"]
    pred = model.quant_predicate
    nn.quantize(model, group_size=q["group_size"], bits=q["bits"], mode=q["mode"],
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and m.weight.shape[-1] % q["group_size"] == 0
                and pred(p, m))
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights, metadata={"format": "mlx"})
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for f in FILES:
        shutil.copy(meta / f, out / f)
    print(f"{out}: {sum(v.nbytes for v in weights.values()) / 1e6:.1f} MB, {len(weights)} tensors")


if __name__ == "__main__":
    main()
