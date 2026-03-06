"""MLX inference port of Doc-to-LoRA (D2L).

Implements the full D2L inference pipeline on Apple Silicon:
  Context Encoder → Perceiver Aggregator → HyperLoRA → LoRA Injection → Generation
"""

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# Perceiver building blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        dt = x.dtype
        x = x.astype(mx.float32)
        x = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return (self.weight * x).astype(dt)


class SiLUMLP(nn.Module):
    """Gated SiLU MLP (same structure as Idefics2MLP)."""

    def __init__(self, in_dim: int, mid_dim: int, out_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, mid_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, mid_dim, bias=False)
        self.down_proj = nn.Linear(mid_dim, out_dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class PerceiverAttention(nn.Module):
    """Multi-head attention for Perceiver (cross or self)."""

    def __init__(self, hidden: int, n_heads: int, head_dim: int, n_kv: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_kv = n_kv
        self.n_rep = n_heads // n_kv
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)

    def __call__(self, latents, is_cross_attn: bool, context=None):
        B, L, _ = latents.shape
        kv_in = context if is_cross_attn else latents
        S = kv_in.shape[1]

        q = self.q_proj(latents).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(kv_in).reshape(B, S, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(kv_in).reshape(B, S, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)

        if self.n_rep > 1:
            k = mx.repeat(k, self.n_rep, axis=1)
            v = mx.repeat(v, self.n_rep, axis=1)

        w = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        w = mx.softmax(w.astype(mx.float32), axis=-1).astype(q.dtype)
        out = (w @ v).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class PerceiverLayer(nn.Module):
    def __init__(self, hidden: int, n_heads: int, head_dim: int, n_kv: int, is_cross_attn: bool, eps: float = 1e-6):
        super().__init__()
        self.is_cross_attn = is_cross_attn
        self.input_latents_layernorm = RMSNorm(hidden, eps)
        self.input_context_layernorm = RMSNorm(hidden, eps) if is_cross_attn else None
        self.self_attn = PerceiverAttention(hidden, n_heads, head_dim, n_kv)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.pre_ff_layernorm = RMSNorm(hidden, eps)
        self.post_ff_layernorm = RMSNorm(hidden, eps)
        self.mlp = SiLUMLP(hidden, hidden * 4, hidden)

    def __call__(self, latents, context=None):
        residual = latents
        lat = self.input_latents_layernorm(latents)
        ctx = self.input_context_layernorm(context) if self.is_cross_attn else lat
        h = self.self_attn(lat, is_cross_attn=self.is_cross_attn, context=ctx)
        h = self.post_attention_layernorm(h)
        h = residual + h
        residual = h
        h = self.pre_ff_layernorm(h)
        h = self.mlp(h)
        h = self.post_ff_layernorm(h)
        return residual + h


class PerceiverResampler(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        hid = cfg["hidden_size"]
        nh = cfg["n_heads"]
        hd = cfg["head_dim"]
        nkv = cfg["num_key_value_heads"]
        nb = cfg["num_blocks"]
        nsa = cfg.get("num_self_attn_per_block", 0)
        shared = cfg.get("shared_weights", False)

        self.n_latents = cfg["n_latents"]
        self.latents_q = mx.zeros((self.n_latents, hid))

        layers = []
        first_xa = PerceiverLayer(hid, nh, hd, nkv, is_cross_attn=True)
        layers.append(first_xa)
        first_sa = []
        for _ in range(nsa):
            sa = PerceiverLayer(hid, nh, hd, nkv, is_cross_attn=False)
            first_sa.append(sa)
            layers.append(sa)

        second_xa = None
        for bi in range(1, nb):
            if shared:
                if bi == 1:
                    second_xa = PerceiverLayer(hid, nh, hd, nkv, is_cross_attn=True)
                layers.append(second_xa)
            else:
                layers.append(PerceiverLayer(hid, nh, hd, nkv, is_cross_attn=True))
            for si in range(nsa):
                if shared:
                    layers.append(first_sa[si])
                else:
                    layers.append(PerceiverLayer(hid, nh, hd, nkv, is_cross_attn=False))

        self.layers = layers
        self.layernorm = RMSNorm(hid)

    def __call__(self, context):
        B = context.shape[0]
        latents = mx.broadcast_to(self.latents_q, (B, self.n_latents, self.latents_q.shape[-1]))
        for layer in self.layers:
            if layer.is_cross_attn:
                latents = layer(latents, context=context)
            else:
                latents = layer(latents)
        return self.layernorm(latents)


class Perceiver(nn.Module):
    """Modality projection → encoder resampler → decoder resampler."""

    def __init__(self, cfg: dict):
        super().__init__()
        p = cfg["perceiver"]
        self.modality_projection = SiLUMLP(p["input_size"], 4 * p["input_size"], p["hidden_size"])

        enc_cfg = {**p, "n_latents": p["n_latent_queries"]}
        self.encoder = PerceiverResampler(enc_cfg)

        n_out_q = cfg["n_output_queries"]
        dec_cfg = {**p, "n_latents": n_out_q, "num_blocks": 1, "num_self_attn_per_block": 0, "shared_weights": False}
        self.decoder = PerceiverResampler(dec_cfg)

    def __call__(self, context):
        projected = self.modality_projection(context)
        latents = self.encoder(projected)
        return self.decoder(latents)


# ---------------------------------------------------------------------------
# HyperLoRA building blocks
# ---------------------------------------------------------------------------


class PerLayerLinear(nn.Module):
    """Per-layer linear transform (replaces einops EinMix)."""

    def __init__(self, n_layers: int, d_in: int, d_out: int, has_bias: bool = True):
        super().__init__()
        self.weight = mx.zeros((n_layers, d_in, d_out))
        self.has_bias = has_bias
        if has_bias:
            self.bias = mx.zeros((n_layers, d_out))

    def __call__(self, x):
        # x: [bs, n_layers, ..., d_in]  weight: [n_layers, d_in, d_out]
        out = x @ self.weight
        if self.has_bias:
            # bias may already have broadcast dims from conversion (e.g. [1,26,1,1,2048])
            # or may be [n_layers, d_out] — either way, broadcasting handles it
            out = out + self.bias
        return out


class ResMLPBlock(nn.Module):
    """Per-layer residual MLP block."""

    def __init__(self, n_layers: int, dim: int, hidden: int):
        super().__init__()
        self.norm_in = nn.LayerNorm(dim)
        self.linear1 = PerLayerLinear(n_layers, dim, hidden)
        self.linear2 = PerLayerLinear(n_layers, hidden, dim)
        self.norm_out = nn.LayerNorm(dim)

    def __call__(self, x):
        h = self.norm_in(x)
        h = nn.silu(self.linear1(h))
        h = self.linear2(h)
        h = self.norm_out(h)
        return x + h


class HyperLoRA(nn.Module):
    """Generates LoRA weights from context features via Perceiver + MLP heads."""

    def __init__(self, cfg: dict):
        super().__init__()
        n_layers = cfg["n_layers"]
        latent = cfg["latent_size"]
        r = cfg["lora_r"]
        modules = cfg["target_modules"]
        d_in = cfg["d_in"]
        d_out = cfg["d_out"]
        per_rank = cfg["per_rank_gen"]

        self.n_layers = n_layers
        self.r = r if per_rank else 1
        self.target_modules = modules
        self.n_modules = len(modules)
        self.d_in = d_in
        self.d_out = d_out

        n_out_q = self.n_modules * self.r
        cfg["n_output_queries"] = n_out_q
        self.perceiver = Perceiver(cfg)

        self.d_lora = max(d_in[m] + d_out[m] for m in modules)

        self.mlp_blocks = [
            ResMLPBlock(n_layers, latent, latent * 4) for _ in range(cfg["num_pre_head_layers"])
        ]

        self.head = PerLayerLinear(n_layers, latent, self.d_lora, has_bias=False)

        self.bias_A = {m: mx.zeros((n_layers, r, d_in[m])) for m in modules}
        self.bias_B = {m: mx.zeros((n_layers, r, d_out[m])) for m in modules}
        self.scaler_A = {m: mx.ones((1, n_layers, r, 1)) for m in modules}
        self.scaler_B = {m: mx.zeros((1, n_layers, r, 1)) for m in modules}

    def __call__(self, ctx_features):
        """
        ctx_features: [bs, n_hidden_states, seq_len, feature_dim]
        Returns dict {module: {"A": [bs, n_layers, r, d_in], "B": ...}}
        """
        bs = ctx_features.shape[0]
        nl = self.n_layers

        # Flatten layer dim into batch: [bs * n_layers, seq_len, feat]
        x = ctx_features.reshape(bs * nl, *ctx_features.shape[2:])

        # Perceiver: [bs*nl, seq_len, feat] → [bs*nl, n_out_q, latent]
        x = self.perceiver(x)

        # [bs*nl, n_modules*r, latent] → [bs, nl, n_modules, r, latent]
        x = x.reshape(bs, nl, self.n_modules, self.r, -1)

        for block in self.mlp_blocks:
            x = block(x)

        # Normalize
        norm = mx.linalg.norm(x, axis=-1, keepdims=True)
        x = x / (norm + 1e-8)

        # Head → [bs, nl, n_modules, r, d_lora]
        flat = self.head(x)

        result = {}
        for i, m in enumerate(self.target_modules):
            lora = flat[:, :, i, :, : self.d_in[m] + self.d_out[m]]
            A = lora[..., : self.d_in[m]]
            B = lora[..., self.d_in[m] :]
            A = A * self.scaler_A[m]
            B = B * self.scaler_B[m]
            result[m] = {"A": A, "B": B}

        return result


# ---------------------------------------------------------------------------
# LoRA injection
# ---------------------------------------------------------------------------


def combine_lora(lora_dict, bias_A, bias_B, use_bias: bool):
    """Concatenate learned bias along the rank dimension."""
    combined = {}
    for m in lora_dict:
        A, B = lora_dict[m]["A"], lora_dict[m]["B"]
        if use_bias:
            A = mx.concatenate([A, bias_A[m][None]], axis=2)
            B = mx.concatenate([B, bias_B[m][None]], axis=2)
        combined[m] = {"A": A, "B": B}
    return combined


class LoRALinear(nn.Module):
    """Wraps an existing linear layer with a LoRA delta."""

    def __init__(self, base, lora_a, lora_b, scaling: float):
        super().__init__()
        self.base = base
        self.lora_a = lora_a  # [r, d_in]
        self.lora_b = lora_b  # [r, d_out]
        self.scaling = scaling

    def __call__(self, x):
        base_out = self.base(x)
        delta = (x @ self.lora_a.T) @ self.lora_b
        return base_out + delta * self.scaling


# ---------------------------------------------------------------------------
# Context encoder
# ---------------------------------------------------------------------------


def _get_core(model):
    """Get the inner transformer from an mlx-lm model."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError("Cannot locate transformer layers in model")


def get_hidden_states(model, input_ids, n_encoder_layers: int, embed_scale: float):
    """Run the base model and collect per-layer hidden states.

    Returns [1, n_encoder_layers+1, seq_len, hidden_size]
    (embedding output + each layer's output, no final norm).
    """
    core = _get_core(model)
    h = core.embed_tokens(input_ids)
    h = h * embed_scale

    T = h.shape[1]
    mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(h.dtype)

    states = [h]
    for layer in core.layers[:n_encoder_layers]:
        h, _ = layer(h, mask=mask)
        states.append(h)

    return mx.stack(states, axis=1)


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------


class D2LModel:
    """Doc-to-LoRA inference on Apple Silicon via MLX.

    Usage::

        model = D2LModel.from_converted("mlx_d2l_weights/")
        model.internalize("Long document text ...")
        print(model.generate("What is the document about?"))
        model.reset()
    """

    def __init__(self, base_model, tokenizer, hyperlora: HyperLoRA, config: dict):
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.hyperlora = hyperlora
        self.config = config
        self._originals: dict[tuple, object] = {}

    # ---- construction ----

    @classmethod
    def from_converted(cls, weights_dir: str, base_model_id: str | None = None):
        """Load a converted D2L model.

        Args:
            weights_dir: directory with config.json + hypernet.safetensors
            base_model_id: override base model (e.g. "mlx-community/gemma-2-2b-it-4bit")
        """
        import mlx_lm
        from safetensors.numpy import load_file

        wdir = Path(weights_dir)
        with open(wdir / "config.json") as f:
            config = json.load(f)

        base_id = base_model_id or config["base_model"]
        print(f"Loading base model: {base_id}")
        base_model, tokenizer = mlx_lm.load(base_id)

        print("Building HyperLoRA ...")
        hyperlora = HyperLoRA(config)

        raw = load_file(str(wdir / "hypernet.safetensors"))
        weights = [(k, mx.array(v)) for k, v in raw.items()]
        hyperlora.load_weights(weights)
        mx.eval(hyperlora.parameters())

        print(f"Loaded {len(weights)} hypernet tensors")
        return cls(base_model, tokenizer, hyperlora, config)

    # ---- internalize ----

    def internalize(self, document: str):
        """Encode a document and inject LoRA weights into the base model."""
        self.reset()

        # Tokenize context the same way the original D2L does
        ctx_ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": document.strip()}],
            tokenize=True,
            add_generation_prompt=True,
            add_special_tokens=False,
        )
        ctx_ids = mx.array(ctx_ids)[None]  # [1, seq_len]

        n_enc = self.config["n_encoder_layers"]
        embed_scale = self.config["embed_scale"]

        print(f"Encoding context ({ctx_ids.shape[1]} tokens, {n_enc} layers) ...")
        features = get_hidden_states(self.base_model, ctx_ids, n_enc, embed_scale)
        mx.eval(features)

        print("Generating LoRA weights ...")
        lora_dict = self.hyperlora(features)
        mx.eval(lora_dict)

        combined = combine_lora(
            lora_dict,
            self.hyperlora.bias_A,
            self.hyperlora.bias_B,
            use_bias=self.config["use_bias"],
        )
        mx.eval(combined)

        scaling = self.config["lora_alpha"]
        core = _get_core(self.base_model)

        for m in combined:
            for li in range(self.config["n_layers"]):
                A = combined[m]["A"][0, li]  # [r, d_in]
                B = combined[m]["B"][0, li]  # [r, d_out]
                layer = core.layers[li]

                if m in ("down_proj", "up_proj", "gate_proj"):
                    orig = layer.mlp.__dict__.get(m) or getattr(layer.mlp, m)
                    self._originals[(li, m)] = orig
                    setattr(layer.mlp, m, LoRALinear(orig, A, B, scaling))
                elif m in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    orig = getattr(layer.self_attn, m)
                    self._originals[(li, m)] = orig
                    setattr(layer.self_attn, m, LoRALinear(orig, A, B, scaling))

        print("Internalization complete.")

    # ---- generation ----

    def generate(self, prompt: str, max_tokens: int = 512, temp: float = 0.0, **kwargs) -> str:
        """Generate text from a raw prompt string.

        For chat-style usage, apply the chat template first::

            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": "Question"}],
                tokenize=False, add_generation_prompt=True,
            )
            model.generate(prompt)
        """
        import mlx_lm

        return mlx_lm.generate(
            self.base_model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            temp=temp,
            verbose=False,
            **kwargs,
        )

    # ---- reset ----

    def reset(self):
        """Remove injected LoRA weights, restore the original model."""
        core = _get_core(self.base_model)
        for (li, m), orig in self._originals.items():
            layer = core.layers[li]
            if m in ("down_proj", "up_proj", "gate_proj"):
                setattr(layer.mlp, m, orig)
            elif m in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, m, orig)
        self._originals.clear()
