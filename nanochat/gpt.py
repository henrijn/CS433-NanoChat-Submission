"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
- Flash Attention 3 integration
"""

from functools import partial
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure Muon's compiled step tolerates >8 distinct matrix shapes (e.g. GQA + MoE + gates + Engram) across pretrain/SFT/RL
torch._dynamo.config.cache_size_limit = max(getattr(torch._dynamo.config, "cache_size_limit", 8), 64)

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW

# Our custom Flash Attention module that automatically uses FA3 when compatible and SDPA fallback otherwise
from nanochat.flash_attention import flash_attn

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6 # number of query heads
    n_kv_head: int = 6 # number of key/value heads (GQA)
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (quarter context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    window_pattern: str = "SSSL"
    # Opt-in Architecture Lab extensions (defaults preserve exact baseline checkpoints)
    mlp_type: str = "relu2"        # "relu2" (default) or "swiglu" (FLOP-matched 8/3 hidden)
    use_unet_skips: bool = False   # U-Net encoder->decoder skip connections (0 extra FLOPs)
    ve_all_layers: bool = False    # Value embeddings on every layer instead of alternating half
    attn_gate: str = "none"        # Qwen Gated Attention (NeurIPS 2025): "none", "head", or "elem"
    attnres_blocks: int = 0        # Kimi Block Attention Residuals (2026): 0=disabled, e.g. 4 blocks
    # Fine-Grained DeepSeekMoE + DeepSeek-V3 aux-loss-free balancing (0 = dense MLP)
    moe_experts: int = 0           # Number of routed experts (e.g. 8 or 16)
    moe_top_k: int = 2             # Active routed experts per token
    moe_shared: int = 1            # Always-on shared experts
    moe_expert_dim: int = 0        # Hidden dim per expert (0 = auto isoFLOP to dense MLP)
    # DeepSeek Engram-style Multi-Slot Context-Gated Conditional Memory (0 = disabled)
    engram_slots: int = 0          # Lookup slots per token (e.g. 4, 8, 16)
    engram_layers: str = ""        # "", "auto" (layers 1 & L//2), "all", or comma indices "1,3,5"
    engram_dim: int = 0            # Slot embedding dim (0 = n_embd, zero projection FLOPs)
    engram_under_ve: bool = False  # Store Engram tables under value_embeds.* for calmer RL LR (0.5x) & WD (10x) in fixed rl.py


def norm(x):
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok

class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def has_ve(layer_idx, n_layer, ve_all_layers=False):
    """Returns True if GPT layer should have Value Embedding."""
    if ve_all_layers:
        return True
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer, config.ve_all_layers) else None
        # Qwen Gated Attention (NeurIPS 2025 Best Paper): sigmoid gate applied right after SDPA
        self.attn_gate = config.attn_gate
        if self.attn_gate == "head":
            self.c_attn_gate = Linear(self.n_embd, self.n_head, bias=False)
        elif self.attn_gate == "elem":
            self.c_attn_gate = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        elif self.attn_gate == "none":
            self.c_attn_gate = None
        else:
            raise ValueError(f"Unknown attn_gate: {self.attn_gate}")

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 3)
            v = v + gate.unsqueeze(-1) * ve

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k) # QK norm
        q = q * 1.2  # sharper attention (split scale between Q and K)
        k = k * 1.2

        # Flash Attention (FA3 or SDPA fallback)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
                ragged=kv_cache.ragged,
            )
            # Advance position after last layer processes
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        # Qwen Gated Attention: query-dependent sparse sigmoid gate right after SDPA
        if self.c_attn_gate is not None:
            if self.attn_gate == "head":
                ag = torch.sigmoid(self.c_attn_gate(x)).view(B, T, self.n_head, 1)
            else:
                ag = torch.sigmoid(self.c_attn_gate(x)).view(B, T, self.n_head, self.head_dim)
            y = y * ag

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class SingleExpert(nn.Module):
    """Single dense FFN expert (all 2D Linear weights for Muon & rl.py compatibility)."""
    def __init__(self, n_embd, hidden_dim, mlp_type="relu2"):
        super().__init__()
        self.mlp_type = mlp_type
        if mlp_type == "swiglu":
            self.c_gate = Linear(n_embd, hidden_dim, bias=False)
            self.c_fc = Linear(n_embd, hidden_dim, bias=False)
            self.c_proj = Linear(hidden_dim, n_embd, bias=False)
        elif mlp_type == "relu2":
            self.c_fc = Linear(n_embd, hidden_dim, bias=False)
            self.c_proj = Linear(hidden_dim, n_embd, bias=False)
        else:
            raise ValueError(f"Unknown mlp_type: {mlp_type}")

    def forward(self, x):
        if self.mlp_type == "swiglu":
            return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))
        return self.c_proj(F.relu(self.c_fc(x)).square())


class MoEMLP(nn.Module):
    """Fine-Grained DeepSeekMoE (shared + top-k routed experts) with DeepSeek-V3 aux-loss-free balancing."""
    def __init__(self, config):
        super().__init__()
        self.n_experts = config.moe_experts
        self.top_k = config.moe_top_k
        self.n_shared = config.moe_shared
        self.balance_gamma = 0.001
        assert 1 <= self.top_k <= self.n_experts
        active = max(1, self.n_shared + self.top_k)
        if config.moe_expert_dim > 0:
            expert_dim = config.moe_expert_dim
        elif config.mlp_type == "swiglu":
            expert_dim = max(64, ((int(8 * config.n_embd / 3 / active) + 63) // 64) * 64)
        else:
            expert_dim = max(64, ((int(4 * config.n_embd / active) + 63) // 64) * 64)
        self.expert_dim = expert_dim
        self.shared = nn.ModuleList([SingleExpert(config.n_embd, expert_dim, config.mlp_type) for _ in range(self.n_shared)])
        self.experts = nn.ModuleList([SingleExpert(config.n_embd, expert_dim, config.mlp_type) for _ in range(self.n_experts)])
        self.router = Linear(config.n_embd, self.n_experts, bias=False)
        # Non-grad bias updated via DeepSeek-V3 sign rule (zero aux-loss gradient interference)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts))

    @torch.compiler.disable
    def _dispatch_routed(self, flat_x, topk_idx, topk_w):
        out = torch.zeros_like(flat_x)
        flat_idx = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1, 1)
        counts = torch.bincount(flat_idx, minlength=self.n_experts)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                target = (flat_x.size(0) * self.top_k) / self.n_experts
                self.expert_bias.add_(self.balance_gamma * torch.sign(target - counts.float()))
                self.expert_bias.clamp_(-2.0, 2.0)
        token_ids = torch.arange(flat_x.size(0), device=flat_x.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)
        # Single GPU sort + single tiny CPU count transfer (eliminates 2*E per-expert GPU-CPU syncs & boolean masks)
        order = torch.argsort(flat_idx)
        sorted_toks = token_ids[order]
        sorted_x = flat_x[sorted_toks]
        sorted_w = flat_w[order]
        counts_list = counts.tolist()
        offset = 0
        zero_touch = None
        for expert, cnt in zip(self.experts, counts_list):
            if cnt > 0:
                sl = slice(offset, offset + cnt)
                e_out = expert(sorted_x[sl]) * sorted_w[sl]
                out.index_add_(0, sorted_toks[sl], e_out)
                offset += cnt
            elif self.training and torch.is_grad_enabled():
                # Ensure every expert has a zero tensor grad (never None) for Muon stacked_grads
                zt = sum(p.sum() for p in expert.parameters()) * 0.0
                zero_touch = zt if zero_touch is None else (zero_touch + zt)
        if zero_touch is not None:
            out = out + zero_touch.to(out.dtype)
        return out

    def forward(self, x):
        B, T, C = x.shape
        flat_x = x.reshape(-1, C)
        out = sum(exp(flat_x) for exp in self.shared) if self.n_shared > 0 else torch.zeros_like(flat_x)
        logits = self.router(flat_x).float()
        scores_for_choice = torch.sigmoid(logits) + self.expert_bias.float()
        _, topk_idx = torch.topk(scores_for_choice, self.top_k, dim=-1)
        raw_w = torch.sigmoid(logits).gather(1, topk_idx)
        topk_w = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(flat_x.dtype)
        out = out + self._dispatch_routed(flat_x, topk_idx, topk_w)
        return out.view(B, T, C)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp_type = config.mlp_type
        if self.mlp_type == "swiglu":
            # FLOP-matched 3-matrix SwiGLU: hidden ≈ 8/3 * n_embd, rounded to multiple of 64
            hidden_dim = ((int(8 * config.n_embd / 3) + 63) // 64) * 64
            self.c_gate = Linear(config.n_embd, hidden_dim, bias=False)
            self.c_fc = Linear(config.n_embd, hidden_dim, bias=False)
            self.c_proj = Linear(hidden_dim, config.n_embd, bias=False)
        elif self.mlp_type == "relu2":
            self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
            self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)
        else:
            raise ValueError(f"Unknown mlp_type: {self.mlp_type}")

    def forward(self, x):
        if self.mlp_type == "swiglu":
            return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MoEMLP(config) if config.moe_experts > 0 else MLP(config)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        self.config = config
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        # Optional U-Net encoder->decoder skip weights (0 extra FLOPs; None when disabled for checkpoint compat)
        if config.use_unet_skips:
            self.unet_skip_weights = nn.Parameter(torch.zeros(config.n_layer // 2))
        else:
            self.register_parameter("unet_skip_weights", None)
        # Optional Kimi Block Attention Residuals (2026): 1D per-layer query vectors (rl.py scalar-group safe!)
        if config.attnres_blocks > 0:
            self.attnres_queries = nn.ParameterList([nn.Parameter(torch.zeros(config.n_embd)) for _ in range(config.n_layer)])
        else:
            self.attnres_queries = None
        # Value embeddings (ResFormer-style): alternating layers or all layers
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer, config.ve_all_layers)})
        # Optional DeepSeek Engram-style Multi-Slot Context-Gated Conditional Memory (0 matmul FLOPs for lookups!)
        engram_idxs = self._parse_engram_layers(config)
        self.engram_layer_idxs = engram_idxs
        if config.engram_slots > 0 and engram_idxs:
            d_mem = config.engram_dim if config.engram_dim > 0 else config.n_embd
            self.engram_mem_dim = d_mem
            if config.engram_under_ve:
                self.engram_tables = None
                for i in engram_idxs:
                    self.value_embeds[f"engram_{i}"] = nn.Embedding(padded_vocab_size, config.engram_slots * d_mem)
            else:
                self.engram_tables = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, config.engram_slots * d_mem) for i in engram_idxs})
            self.engram_gates = nn.ModuleDict({str(i): Linear(config.n_embd, config.engram_slots, bias=False) for i in engram_idxs})
            self.engram_projs = nn.ModuleDict({str(i): Linear(d_mem, config.n_embd, bias=False) for i in engram_idxs}) if d_mem != config.n_embd else None
            self.engram_scales = nn.Parameter(torch.full((len(engram_idxs),), 0.1))
        else:
            self.engram_mem_dim = 0
            self.engram_tables = None
            self.engram_gates = None
            self.engram_projs = None
            self.register_parameter("engram_scales", None)
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute is enough
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            if block.attn.c_attn_gate is not None:
                torch.nn.init.uniform_(block.attn.c_attn_gate.weight, 0.0, 0.02)
            if isinstance(block.mlp, MoEMLP):
                torch.nn.init.uniform_(block.mlp.router.weight, -s * 0.2, s * 0.2)
                block.mlp.expert_bias.zero_()
                for exp in list(block.mlp.shared) + list(block.mlp.experts):
                    torch.nn.init.uniform_(exp.c_fc.weight, -s * 0.4, s * 0.4)
                    if hasattr(exp, "c_gate"):
                        torch.nn.init.uniform_(exp.c_gate.weight, -s * 0.4, s * 0.4)
                    torch.nn.init.zeros_(exp.c_proj.weight)
            else:
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
                if hasattr(block.mlp, "c_gate"):
                    torch.nn.init.uniform_(block.mlp.c_gate.weight, -s * 0.4, s * 0.4)
                torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Per-layer scalars
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout/unet/attnres scalars and smear gate must be explicitly initialized
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        if self.unet_skip_weights is not None:
            torch.nn.init.zeros_(self.unet_skip_weights)
        if self.attnres_queries is not None:
            for q in self.attnres_queries:
                torch.nn.init.zeros_(q)

        # Value embeddings (init like c_v: uniform with same std; engram_* tables under value_embeds use 0.5x bound)
        for k, ve in self.value_embeds.items():
            bound = s * 0.5 if k.startswith("engram_") else s
            torch.nn.init.uniform_(ve.weight, -bound, bound)

        # Engram multi-slot conditional memory tables & gates
        if self.engram_gates is not None:
            if self.engram_tables is not None:
                for et in self.engram_tables.values():
                    torch.nn.init.uniform_(et.weight, -s * 0.5, s * 0.5)
            for eg in self.engram_gates.values():
                torch.nn.init.uniform_(eg.weight, 0.0, 0.02)
            if self.engram_projs is not None:
                for ep in self.engram_projs.values():
                    torch.nn.init.zeros_(ep.weight)
            torch.nn.init.constant_(self.engram_scales, 0.1)

        # Gate weights init with small positive values so gates start slightly above neutral
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # Cast embeddings to COMPUTE_DTYPE: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)
            if self.engram_tables is not None:
                for et in self.engram_tables.values():
                    et.to(dtype=COMPUTE_DTYPE)

    @staticmethod
    def _parse_engram_layers(config):
        if config.engram_slots <= 0:
            return []
        spec = (config.engram_layers or "auto").strip().lower()
        if spec == "auto":
            return sorted({min(1, config.n_layer - 1), config.n_layer // 2})
        if spec == "all":
            return list(range(config.n_layer))
        return sorted({int(x) for x in spec.split(",") if x.strip() and 0 <= int(x) < config.n_layer})

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (quarter context)
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        # Map characters to window sizes
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128  # ceil to FA3 tile size (2048 -> 768)
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * effective_seq_len accounts for key @ query matmul flops inside attention.
        With sliding windows, effective_seq_len varies per layer (capped by window size).
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self):
        """
        The number of active parameters that participate in matmuls per token,
        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every
        matmul in this model goes through the Linear class, while non-matmul params
        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.
        For MoEMLP routed experts, only top_k / n_experts execute per token.
        """
        total = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        inactive = 0
        for mod in self.modules():
            if isinstance(mod, MoEMLP):
                routed_total = sum(m.weight.numel() for m in mod.experts.modules() if isinstance(m, Linear))
                inactive += routed_total * (mod.n_experts - mod.top_k) // mod.n_experts
        return total - inactive

    def estimate_decode_flops(self, context_len):
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over min(context, window) per layer.
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = sum(4 * h * q * min(context_len, window) for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens):
        """Forward FLOPs to prefill a prompt: causal, so token t attends to min(t, window)."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = min(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        return prefill_flops

    def kv_bytes_per_token(self):
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize # the KV cache is kept in the compute dtype
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len):
        """Bytes of KV cache *read* by one decode step at a given context length, per row.
        Sliding window layers only attend to (and read) the last `window` tokens."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for window, _ in self.window_sizes:
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * min(context_len, window)
        return total

    def num_scaling_params(self):
        """
        Return detailed parameter counts for scaling law analysis.
        Different papers use different conventions:
        - Kaplan et al. excluded embedding parameters
        - Chinchilla included all parameters
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper)
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper)

        Returns a dict with counts for each parameter group, so downstream analysis
        can experiment with which combination gives the cleanest scaling laws.
        """
        # Count each group separately (mirrors the grouping in setup_optimizers)
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        if self.engram_tables is not None:
            value_embeds += sum(p.numel() for p in self.engram_tables.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        if self.engram_gates is not None:
            transformer_matrices += sum(p.numel() for p in self.engram_gates.parameters())
        if self.engram_projs is not None:
            transformer_matrices += sum(p.numel() for p in self.engram_projs.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        if self.unet_skip_weights is not None:
            scalars += self.unet_skip_weights.numel()
        if self.attnres_queries is not None:
            scalars += sum(p.numel() for p in self.attnres_queries)
        if self.engram_scales is not None:
            scalars += self.engram_scales.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, scalar_lr=0.5):
        # Your optimizer, for pretraining and SFT (README §5.3): every group is Muon ('muon', matrices only) or AdamW
        # ('adamw'); change the groups and their hyperparameters here. RL does not use this (nanochat/rl.py).
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        matrix_params = list(self.transformer.h.parameters())
        if self.engram_gates is not None:
            matrix_params += list(self.engram_gates.parameters())
        if self.engram_projs is not None:
            matrix_params += list(self.engram_projs.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        if self.engram_tables is not None:
            value_embeds_params += list(self.engram_tables.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        if self.unet_skip_weights is not None:
            smear_params.append(self.unet_skip_weights)
        if self.attnres_queries is not None:
            smear_params += list(self.attnres_queries)
        if self.engram_scales is not None:
            smear_params.append(self.engram_scales)
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            dict(kind='adamw', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        # Muon groups (matrix params, grouped by shape for stacking)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        if kv_cache is not None and kv_cache.ragged:
            # batched generation over several prompts: every row is at its own position
            pos = kv_cache.cache_seqlens.long().unsqueeze(1) + torch.arange(T, device=idx.device).unsqueeze(0) # (B, T)
            cos_sin = self.cos[0, pos], self.sin[0, pos] # (B, T, 1, head_dim/2)
        else:
            T0 = 0 if kv_cache is None else kv_cache.get_pos()
            cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Embed the tokens
        x = self.transformer.wte(idx) # embed current token
        x = x.to(COMPUTE_DTYPE) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        if kv_cache is None:
            # Training / naive generate: full sequence available, use fast slice
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            # KV cache inference: read prev embedding from cache, store current for next step
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                # Prefill: apply smear to positions 1+, same as training
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                # Decode: single token, use cached prev embedding
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_pre_smear

        # Forward the trunk of the Transformer
        x0 = x  # save initial normalized embedding for x0 residual
        n_layer = self.config.n_layer
        n_encoder = n_layer // 2
        skip_stack = []
        backout_layer = n_layer // 2  # cache at halfway point
        x_backout = None
        engram_pos = {li: k for k, li in enumerate(self.engram_layer_idxs)}
        # Kimi Block Attention Residuals state (if enabled)
        use_attnres = self.attnres_queries is not None
        if use_attnres:
            ar_block_size = max(1, (n_layer + self.config.attnres_blocks - 1) // self.config.attnres_blocks)
            ar_blocks = [x0]
            ar_partial = None

        for i, block in enumerate(self.transformer.h):
            if use_attnres:
                # Depth-wise softmax attention over completed blocks + current partial block
                sources = ar_blocks if ar_partial is None else (ar_blocks + [ar_partial])
                V = torch.stack(sources, dim=0)  # (K, B, T, C)
                K_norm = norm(V)
                q_w = self.attnres_queries[i].to(x.dtype)
                logits_ar = (K_norm * q_w).sum(dim=-1)  # (K, B, T)
                alpha_ar = F.softmax(logits_ar.float(), dim=0).to(x.dtype)
                x = (alpha_ar.unsqueeze(-1) * V).sum(dim=0)
            else:
                x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            if self.unet_skip_weights is not None and i >= n_layer - n_encoder:
                k = n_layer - 1 - i
                x = x + self.unet_skip_weights[k].to(x.dtype) * skip_stack[k]
            if self.engram_gates is not None and i in engram_pos:
                si = str(i)
                et = self.value_embeds[f"engram_{i}"] if self.config.engram_under_ve else self.engram_tables[si]
                e = et(idx).to(x.dtype).view(B, T, self.config.engram_slots, self.engram_mem_dim)
                alpha_e = torch.sigmoid(self.engram_gates[si](norm(x))) / (self.config.engram_slots ** 0.5)
                mem = (alpha_e.unsqueeze(-1) * e).sum(dim=2)
                if self.engram_projs is not None:
                    mem = self.engram_projs[si](mem)
                x = x + self.engram_scales[engram_pos[i]].to(x.dtype) * mem
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x_in = x
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if use_attnres:
                delta = x - x_in
                ar_partial = delta if ar_partial is None else (ar_partial + delta)
                if (i + 1) % ar_block_size == 0 or i == n_layer - 1:
                    ar_blocks.append(ar_partial)
                    ar_partial = None
            if self.unet_skip_weights is not None and i < n_encoder:
                skip_stack.append(x)
            if i == backout_layer:
                x_backout = x
        if use_attnres:
            # Final readout combines all completed blocks cleanly (touch unused resid/x0 lambdas so grad is never None in MuonAdamW)
            x = sum(ar_blocks) + 0.0 * (self.resid_lambdas.sum() + self.x0_lambdas.sum()).to(x.dtype)
        # Subtract mid-layer residual to remove low-level features before logit projection
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size] # slice to remove padding
        logits = logits.float() # switch to fp32 for logit softcap and loss computation
        logits = softcap * torch.tanh(logits / softcap) # squash the logits

        if targets is not None:
            # training: given the targets, compute and return the loss
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
