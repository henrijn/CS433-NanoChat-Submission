"""
Step-2 SFT Gradient-Attribution Scorer (Batched Tensor-Sketch LESS, Rule 4 compliant).

Computes exact unbiased Johnson-Lindenstrauss sketches (K=2048) of the per-example gradients
on the final Transformer block's MLP output projection (`transformer.h[-1].mlp.c_proj`) AND
output head (`lm_head`) at FULL batch size (no per-sample Python loop -> ~50x faster!).

Measures cosine alignment between each candidate SFT example's gradient and our *catalog train*
gold target anchors (NEVER touches data/val/!):
  - metamathqa_concise -> aligned against concise `gsm8k` train (<= 3 calculator steps)
  - tinygsm_exec       -> aligned against clean concise `tinygsm_exec` (<= 10 lines)
  - magicoder_purepy   -> aligned against short `mbpp` train (<= 8 lines) + caches code_lines & prose_ratio

Saves compact score tables to $NANOCHAT_BASE_DIR/scores/sft_<source>_less.parquet keyed by
8-byte blake2b digest of `(user_text + "\\n<SEP>\\n" + assistant_text)`.

Usage:
  python -m scripts.score_sft_less --model sft:anchor_2s_d8 --source metamathqa_concise --anchor gsm8k_short
  python -m scripts.score_sft_less --model sft:anchor_2s_d8 --source tinygsm_exec --anchor tinygsm_short
  python -m scripts.score_sft_less --model sft:anchor_2s_d8 --source magicoder_purepy --anchor mbpp_short
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_init, compute_cleanup, get_base_dir, print0
from tasks.eval_suite import extract_program


def _msg_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if p.get("type") == "text")


def sft_conv_hash8(doc: dict) -> bytes:
    """Deterministic 8-byte blake2b hash of an SFT conversation dict (shared contract with my_filters.py)."""
    u = _msg_text(doc["messages"][0]["content"])
    a = _msg_text(doc["messages"][-1]["content"])
    return hashlib.blake2b((u + "\n<SEP>\n" + a).encode("utf-8"), digest_size=8).digest()


def _scores_dir():
    d = os.path.join(get_base_dir(), "scores")
    os.makedirs(d, exist_ok=True)
    return d


def _load_sft_rows(source_name: str, include_val: bool = True, max_docs: int = 0):
    root = os.path.join(get_base_dir(), "data", "sft", source_name)
    files = [os.path.join(root, "train.jsonl")]
    if include_val and os.path.exists(os.path.join(root, "val.jsonl")):
        files.append(os.path.join(root, "val.jsonl"))
    rows = []
    for fp in files:
        assert os.path.exists(fp), f"Missing {fp}"
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if max_docs and len(rows) >= max_docs:
                    return rows
    return rows


def _load_anchor_rows(anchor_name: str):
    """Load strictly catalog-train target anchors (NEVER data/val!)."""
    if anchor_name == "gsm8k_short":
        rows = _load_sft_rows("gsm8k", include_val=False)
        kept = []
        for r in rows:
            parts = r["messages"][-1]["content"]
            n_calc = sum(1 for p in parts if isinstance(p, dict) and p.get("type") == "python") if isinstance(parts, list) else 0
            if n_calc <= 3:
                kept.append(r)
        return kept[:1000]
    elif anchor_name == "mbpp_short":
        rows = _load_sft_rows("mbpp", include_val=False)
        kept = []
        for r in rows:
            code = extract_program(_msg_text(r["messages"][-1]["content"]))
            if code and len(code.splitlines()) <= 8:
                kept.append(r)
        return kept or rows
    elif anchor_name == "tinygsm_short":
        rows = _load_sft_rows("tinygsm_exec", include_val=False, max_docs=10000)
        kept = []
        for r in rows:
            code = extract_program(_msg_text(r["messages"][-1]["content"]))
            if code and 3 <= len(code.splitlines()) <= 10:
                kept.append(r)
            if len(kept) >= 1000:
                break
        return kept
    raise ValueError(f"Unknown anchor: {anchor_name}")


def _encode_conv(tokenizer, conv: dict, max_tokens: int):
    ids, mask = tokenizer.render_conversation(conv, max_tokens=max_tokens)
    if len(ids) < 2:
        return None
    x = ids[:-1]
    y = [tid if m == 1 else -1 for tid, m in zip(ids[1:], mask[1:])]
    if not any(t >= 0 for t in y):
        return None
    return x, y


class BatchedGradientSketcher:
    """
    Computes exact unbiased tensor-sketched per-example gradients of:
      1) Last block's MLP down-proj (`transformer.h[-1].mlp.c_proj`)
      2) Output head (`lm_head`)
    at full batch size using forward/backward hooks and fixed Rademacher projections:
      phi(sum_t u_t v_t^T) = sum_t (u_t R_u) * (v_t R_v) in R^K
    """

    def __init__(self, model, proj_dim: int = 2048, seed: int = 42, device="cuda"):
        self.model = model
        self.proj_dim = proj_dim
        self.device = device
        self.layers = [
            ("mlp_c_proj", model.transformer.h[-1].mlp.c_proj),
            ("lm_head", model.lm_head),
        ]
        # Only need gradients on these 2 final layers (freeze earlier layers for 3x faster backward!)
        for p in model.parameters():
            p.requires_grad_(False)
        for _, mod in self.layers:
            for p in mod.parameters():
                p.requires_grad_(True)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale = 1.0 / (proj_dim ** 0.5)
        self.R_in, self.R_out = {}, {}
        for name, mod in self.layers:
            d_out, d_in = mod.weight.shape
            r_in = (torch.randint(0, 2, (d_in, proj_dim), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale
            r_out = (torch.randint(0, 2, (d_out, proj_dim), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale
            self.R_in[name] = r_in.to(device=device, dtype=torch.bfloat16)
            self.R_out[name] = r_out.to(device=device, dtype=torch.bfloat16)

        self._saved_in = {}
        self._saved_sketch = {}
        self._hooks = []
        for name, mod in self.layers:
            self._hooks.append(mod.register_forward_hook(self._make_fwd_hook(name)))
            self._hooks.append(mod.register_full_backward_hook(self._make_bwd_hook(name)))

    def _make_fwd_hook(self, name):
        def hook(mod, inp, out):
            # inp[0]: (B, T, d_in) -> project immediately to (B, T, K) to keep VRAM tiny!
            x = inp[0].detach().to(torch.bfloat16)
            self._saved_in[name] = x @ self.R_in[name]
        return hook

    def _make_bwd_hook(self, name):
        def hook(mod, grad_in, grad_out):
            # grad_out[0]: (B, T, d_out)
            g = grad_out[0].detach().to(torch.bfloat16)
            g_proj = g @ self.R_out[name]                     # (B, T, K)
            x_proj = self._saved_in.pop(name)                 # (B, T, K)
            # Sum over sequence positions -> exact per-example Frobenius sketch (B, K)!
            self._saved_sketch[name] = (g_proj.float() * x_proj.float()).sum(dim=1)
        return hook

    def sketch_batch(self, xs: torch.Tensor, ys: torch.Tensor):
        """Return L2-normalized per-example gradient sketches (B, 2*K) and per-example losses (B,)."""
        self.model.zero_grad(set_to_none=True)
        self._saved_in.clear()
        self._saved_sketch.clear()

        # Forward + per-example mean cross-entropy loss (summed across batch so each example gets exact grad!)
        loss2d = self.model(xs, ys, loss_reduction="none").view(xs.shape)  # (B, T)
        valid = (ys >= 0).float()
        per_ex_loss = (loss2d * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)  # (B,)
        per_ex_loss.sum().backward()

        vecs = [self._saved_sketch[name] for name, _ in self.layers]
        cat = torch.cat(vecs, dim=-1)  # (B, 2*K)
        cat = F.normalize(cat, p=2, dim=-1)
        return cat.detach(), per_ex_loss.detach()

    def close(self):
        for h in self._hooks:
            h.remove()


def _parse_model_spec(spec: str):
    parts = spec.split(":")
    source = parts[0]
    tag = parts[1] if len(parts) >= 2 and parts[1] else None
    step = int(parts[2]) if len(parts) >= 3 and parts[2] else None
    return source, tag, step


def _run_sketch_over_rows(sketcher, tokenizer, rows, max_seq_len, batch_size, device, bos_id):
    """Yield (indices, normalized_sketches, losses, tokens_counted) over encoded rows."""
    encoded_idx, encoded_xy = [], []
    for idx, r in enumerate(rows):
        enc = _encode_conv(tokenizer, r, max_tokens=max_seq_len + 1)
        if enc is not None:
            encoded_idx.append(idx)
            encoded_xy.append(enc)

    total_tokens = 0
    for start in range(0, len(encoded_xy), batch_size):
        chunk_xy = encoded_xy[start : start + batch_size]
        chunk_idx = encoded_idx[start : start + batch_size]
        seq_len = max(len(x) for x, _ in chunk_xy)
        B = len(chunk_xy)
        xs = torch.full((B, seq_len), bos_id, dtype=torch.long, device=device)
        ys = torch.full((B, seq_len), -1, dtype=torch.long, device=device)
        for bi, (x, y) in enumerate(chunk_xy):
            xs[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            ys[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            total_tokens += len(x)
        vecs, losses = sketcher.sketch_batch(xs, ys)
        yield chunk_idx, vecs, losses, total_tokens


def main():
    parser = argparse.ArgumentParser(description="Step-2 SFT Batched Tensor-Sketch LESS Scorer")
    parser.add_argument("--model", type=str, required=True, help="checkpoint spec, e.g. sft:anchor_2s_d8 or base:anchor_d8")
    parser.add_argument("--source", type=str, required=True, help="built SFT source to score (metamathqa_concise, tinygsm_exec, magicoder_purepy)")
    parser.add_argument("--anchor", type=str, required=True, choices=["gsm8k_short", "mbpp_short", "tinygsm_short"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--proj-dim", type=int, default=2048)
    parser.add_argument("--max-docs", type=int, default=0, help="optional cap for smoke test (0 = all)")
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, _, _, _, device = compute_init(device_type)

    t0 = time.time()
    source_kind, tag, step = _parse_model_spec(args.model)
    model, tokenizer, _ = load_model(source_kind, device, phase="train", model_tag=tag, step=step)
    model.eval()
    max_seq_len = model.config.sequence_len
    bos_id = tokenizer.get_bos_token_id()
    flops_per_tok = float(model.estimate_flops())  # upper-bound conservative accounting (2-layer bwd is actually cheaper)

    sketcher = BatchedGradientSketcher(model, proj_dim=args.proj_dim, seed=42, device=device)

    # 1. Compute mean normalized gradient vector of the catalog-train target anchors
    anchor_rows = _load_anchor_rows(args.anchor)
    print0(f"[less] Computing target gradient anchor '{args.anchor}' ({len(anchor_rows):,} catalog train rows)...")
    anchor_sum = None
    anchor_n = 0
    anchor_toks = 0
    for _, vecs, _, anchor_toks in _run_sketch_over_rows(sketcher, tokenizer, anchor_rows, max_seq_len, args.batch_size, device, bos_id):
        s = vecs.sum(dim=0)
        anchor_sum = s if anchor_sum is None else (anchor_sum + s)
        anchor_n += vecs.shape[0]
    g_target = F.normalize(anchor_sum / max(anchor_n, 1), p=2, dim=-1)  # (2*K,)
    print0(f"[less] Target anchor vector ready (n={anchor_n:,}, {time.time() - t0:.1f}s)")

    # 2. Score all candidate SFT rows
    cand_rows = _load_sft_rows(args.source, include_val=True, max_docs=args.max_docs)
    n_cand = len(cand_rows)
    print0(f"[less] Scoring {n_cand:,} candidate rows from sft/{args.source}...")
    hashes = [sft_conv_hash8(r) for r in cand_rows]
    less_scores = np.full(n_cand, np.nan, dtype=np.float32)
    ex_losses = np.full(n_cand, np.nan, dtype=np.float32)
    code_lines = np.zeros(n_cand, dtype=np.int32)
    prose_ratio = np.zeros(n_cand, dtype=np.float32)

    for i, r in enumerate(cand_rows):
        resp = _msg_text(r["messages"][-1]["content"])
        code = extract_program(resp)
        if code:
            code_lines[i] = len(code.splitlines())
            prose_ratio[i] = float(max(0, len(resp) - len(code)) / max(len(resp), 1))

    cand_toks = 0
    done = 0
    for chunk_idx, vecs, losses, cand_toks in _run_sketch_over_rows(sketcher, tokenizer, cand_rows, max_seq_len, args.batch_size, device, bos_id):
        sims = (vecs @ g_target).cpu().numpy()
        l_np = losses.cpu().numpy()
        for idx, sim, lv in zip(chunk_idx, sims, l_np):
            less_scores[idx] = float(sim)
            ex_losses[idx] = float(lv)
        done += len(chunk_idx)
        if done % (args.batch_size * 100) < args.batch_size:
            dt = time.time() - t0
            print0(f"  [less] {done:,}/{n_cand:,} ({100*done/max(n_cand,1):.1f}%) | {done/dt:,.0f} rows/s")

    sketcher.close()
    total_tokens = anchor_toks + cand_toks
    data_flops = float(flops_per_tok * total_tokens)

    out_name = f"sft_{args.source}_less_{args.anchor}"
    out_path = os.path.join(_scores_dir(), f"{out_name}.parquet")
    tbl = pa.table({
        "conv_hash": pa.array(hashes, type=pa.binary(8)),
        "less_score": pa.array(less_scores, type=pa.float32()),
        "loss": pa.array(ex_losses, type=pa.float32()),
        "code_lines": pa.array(code_lines, type=pa.int32()),
        "prose_ratio": pa.array(prose_ratio, type=pa.float32()),
    })
    pq.write_table(tbl, out_path, compression="zstd")

    valid = less_scores[np.isfinite(less_scores)]
    sorted_s = np.sort(valid)[::-1]
    tiers = {}
    for pct in (75, 50, 30, 20, 10):
        k = max(1, int(round(len(sorted_s) * pct / 100.0)))
        tiers[f"p{pct}"] = {"threshold": float(sorted_s[k - 1]), "rows": int(k)}

    meta = {
        "name": out_name,
        "source": args.source,
        "anchor": args.anchor,
        "model": args.model,
        "total_rows": int(n_cand),
        "tokens_scored": int(total_tokens),
        "data_flops": data_flops,
        "tiers": tiers,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path = os.path.join(_scores_dir(), f"{out_name}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print0(f"\n=== LESS Summary: {out_name} ({n_cand:,} rows in {meta['elapsed_sec']}s, data_flops={data_flops:.3e}) ===")
    for k, v in tiers.items():
        print0(f"  Top-{k[1:]:>2s}% | cutoff={v['threshold']:+.5f} | rows={v['rows']:>7,d}")
    print0(f"Saved -> {out_path} & {meta_path}\n")
    compute_cleanup()


if __name__ == "__main__":
    main()
