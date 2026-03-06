"""Convert a Doc-to-LoRA PyTorch checkpoint to MLX format.

Usage (run on a machine with torch + the original codebase):
    python -m mlx_d2l.convert \
        trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        mlx_d2l_weights/
"""

import json
import os
import re
import sys

import numpy as np


def remap_key(key: str) -> str:
    """Remap PyTorch checkpoint key to MLX model structure."""
    key = key.replace("_orig_mod.", "")
    key = key.replace("aggregator.perceiver.", "perceiver.")

    # ResMLPBlockPerLayer: layers.N.layers.{0,1,3,4} → mlp_blocks.N.{norm_in,linear1,linear2,norm_out}
    m = re.match(r"layers\.(\d+)\.layers\.(\d+)\.(.*)", key)
    if m:
        block_idx, sub_idx, rest = m.group(1), m.group(2), m.group(3)
        sub_map = {"0": "norm_in", "1": "linear1", "3": "linear2", "4": "norm_out"}
        if sub_idx in sub_map:
            return f"mlp_blocks.{block_idx}.{sub_map[sub_idx]}.{rest}"

    return key


def convert(checkpoint_path: str, output_dir: str):
    import torch

    sys.path.insert(0, "src")

    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, weights_only=False)

    hypernet_config = state_dict.pop("hypernet_config")
    ctx_encoder_args = state_dict.pop("ctx_encoder_args")
    base_model_name = state_dict.pop("base_model_name_or_path")

    lora_config = hypernet_config.lora_config
    agg_config = hypernet_config.aggregator_config

    # Detect embed scaling (Gemma models scale by sqrt(hidden_size))
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(base_model_name, trust_remote_code=True)
    model_type = getattr(hf_config, "model_type", "")
    embed_scale = float(hf_config.hidden_size**0.5) if "gemma" in model_type else 1.0

    # Determine context encoder layer count
    n_base_layers = hf_config.num_hidden_layers
    ctx_last = ctx_encoder_args.ctx_encoder_last_layer
    if ctx_last is not None:
        n_encoder_layers = ctx_last - 1
    else:
        n_encoder_layers = n_base_layers - 1

    config = {
        "base_model": base_model_name,
        "embed_scale": embed_scale,
        "n_encoder_layers": n_encoder_layers,
        "ctx_encoder_type": ctx_encoder_args.ctx_encoder_type,
        "n_layers": len(hypernet_config.layer_indices),
        "latent_size": hypernet_config.latent_size,
        "lora_r": lora_config.r,
        "lora_alpha": float(lora_config.lora_alpha),
        "target_modules": sorted(lora_config.target_modules),
        "per_rank_gen": hypernet_config.per_rank_gen,
        "per_layer_processing": hypernet_config.per_layer_processing,
        "num_pre_head_layers": hypernet_config.num_pre_head_layers,
        "use_bias": hypernet_config.use_bias,
        "d_in": hypernet_config.feature_sizes[0],
        "d_out": hypernet_config.feature_sizes[1],
        "base_hidden_size": hypernet_config.base_hidden_size,
        "layer_to_layer": agg_config.layer_to_layer_ctx_encoder,
        "perceiver": {
            "hidden_size": agg_config.output_size,
            "input_size": agg_config.feature_size,
            "n_latent_queries": agg_config.n_latent_queries,
            "num_blocks": agg_config.num_blocks,
            "num_self_attn_per_block": agg_config.num_self_attn_per_block,
            "shared_weights": agg_config.shared_weights,
            "n_heads": 16,
            "head_dim": 128,
            "num_key_value_heads": 4,
        },
    }

    os.makedirs(output_dir, exist_ok=True)

    # Remap and convert weights
    from safetensors.numpy import save_file

    weights = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            new_key = remap_key(key)
            weights[new_key] = value.float().cpu().numpy()

    save_file(weights, os.path.join(output_dir, "hypernet.safetensors"))
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"Saved config to {output_dir}/config.json")
    print(f"Saved weights to {output_dir}/hypernet.safetensors")
    print(f"  {len(weights)} tensors, {sum(v.nbytes for v in weights.values()) / 1e6:.1f} MB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python -m mlx_d2l.convert <checkpoint.bin> <output_dir>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
