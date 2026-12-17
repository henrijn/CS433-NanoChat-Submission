"""
Direct Open Decision-Model Data Scorer using fastino/GLiDE-9B (Rule 4 compliant).

Runs inside an isolated Python 3.12 virtualenv (/scratch/$USER/venv_glide) with
PYTHONPATH=/scratch/$USER/GLiDE-9B:. so NanoChat's Python 3.10 .venv is never touched.

Modes:
  1. calibrate   : 30s ROC-AUC sanity check on 150 gold catalog-train rows (gsm8k / mbpp+tinygsm)
                   vs 150 random pretrain docs (NEVER touches data/val/!).
  2. score_built : Score 100% of an already-built pretrain source in $NANOCHAT_BASE_DIR/data/<source>
                   (e.g. codeparrot_clean, all 10 shards = ~320K docs -> ~20 min on 4x L40S).
  3. score_hf    : Stream raw HuggingFace catalog shards via /scratch/$USER/hf_raw_cache (zero /work
                   raw bloat!), apply Step-1 deterministic filter (+ optional cross-shard near-dedup),
                   score with GLiDE-9B, and save resumable per-shard score parquets in
                   $NANOCHAT_BASE_DIR/scores/shards/ plus merged $NANOCHAT_BASE_DIR/scores/<out>.parquet.
  4. merge_shards: Merge all per-shard score parquets from score_hf into final <out>.parquet + _meta.json.

All FLOPs are tracked exactly via GLiDE-9B's returned `usage["input_tokens"]` x 2 * N_active (6.92B).
"""

import argparse
import glob
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# GLiDE-9B has 7.94B total params, of which 1.017B are token embeddings -> 6.923B active non-embed params
GLIDE_9B_ACTIVE_PARAMS = 6.923e9


def doc_hash8(text: str) -> bytes:
    """Exact 8-byte blake2b digest matching my_filters.py."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def strip_leading_code_comments(code: str) -> str:
    """Strip leading copyright/license comment blocks ONLY for scorer input (never modifies saved docs!)."""
    lines = code.splitlines()
    i = 0
    n = len(lines)
    # Skip shebang, encoding, blank lines, and leading # comment blocks
    while i < n:
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        # Also skip a leading module docstring if it looks like a license header
        if i == 0 or all((not ln.strip() or ln.strip().startswith("#")) for ln in lines[:i]):
            if s.startswith(('"""', "'''")):
                q = s[:3]
                if len(s) >= 6 and s.endswith(q) and ("copyright" in s.lower() or "license" in s.lower()):
                    i += 1
                    continue
                j = i + 1
                while j < n and q not in lines[j]:
                    j += 1
                block = "\n".join(lines[i : j + 1]).lower()
                if "copyright" in block or "licensed under" in block or "permission is hereby granted" in block:
                    i = j + 1
                    continue
        break
    stripped = "\n".join(lines[i:]).strip()
    return stripped if len(stripped) >= 40 else code


def prepare_state_text(text: str, domain: str, max_chars: int = 2400) -> str:
    """Prepare compact, clean document preview for single-pass GLiDE scoring."""
    if domain == "code":
        text = strip_leading_code_comments(text)
    if len(text) <= max_chars:
        return text
    # Keep head (75%) + tail (25%) so GLiDE sees both problem statement AND final solution/return!
    head_len = int(max_chars * 0.75)
    tail_len = max_chars - head_len
    return text[:head_len] + "\n...\n" + text[-tail_len:]


def extract_expected_score(ans, n_levels: int = 6) -> float:
    """Extract calibrated continuous expected score in [0, n_levels - 1] from any GLiDE answer dict."""
    if ans is None:
        return float("nan")
    if isinstance(ans, (int, float)):
        return float(ans)
    if isinstance(ans, dict):
        # 1. Explicit probabilities list/dict (preferred: exact calibrated expected value!)
        for k in ("probabilities", "probs", "distribution", "scores"):
            p = ans.get(k)
            if isinstance(p, (list, tuple)) and len(p) == n_levels:
                return float(sum(i * float(v) for i, v in enumerate(p)))
            if isinstance(p, dict) and len(p) == n_levels:
                vals = list(p.values())
                # If keys start with integer labels ("0", "1", ...), align by label index
                try:
                    pairs = [(int(str(kk).split()[0].split("-")[0]), float(vv)) for kk, vv in p.items()]
                    if all(0 <= idx < n_levels for idx, _ in pairs):
                        return float(sum(idx * vv for idx, vv in pairs))
                except Exception:
                    pass
                return float(sum(i * float(v) for i, v in enumerate(vals)))
        # 2. Direct expected/score/value scalar
        for k in ("expected", "expected_score", "score", "value", "mean"):
            v = ans.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        # 3. Binary noul fallback
        if "yes" in ans and isinstance(ans["yes"], (int, float)):
            return float(ans["yes"]) * (n_levels - 1)
    return float("nan")


def compute_roc_auc(pos_scores, neg_scores) -> float:
    """Exact Mann-Whitney U ROC-AUC without requiring scikit-learn."""
    pos = [x for x in pos_scores if math.isfinite(x)]
    neg = [x for x in neg_scores if math.isfinite(x)]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def load_rubric(rubrics_path: str, domain: str):
    with open(rubrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    spec = data[domain]
    qkey = spec["question_key"]
    questions = {qkey: spec["question"]}
    n_levels = len(spec["question"].get("criteria", [])) or 6
    return qkey, questions, n_levels


def score_texts_batched(model, texts, domain: str, qkey: str, questions: dict, n_levels: int,
                        batch_size: int = 32, max_chars: int = 2400, print_first_raw: bool = False):
    """Score a list of texts with length-sorted GLiDE.decide_batch, preserving exact input order."""
    n = len(texts)
    if n == 0:
        return [], 0
    states = [prepare_state_text(t, domain, max_chars) for t in texts]
    # Sort by length so every micro-batch has near-identical sequence length (kills padding waste)
    order = sorted(range(n), key=lambda i: len(states[i]))
    scores = [float("nan")] * n
    total_in_toks = 0
    printed = False
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        reqs = [{"state": states[i], "questions": questions} for i in idxs]
        res_list = model.decide_batch(reqs)
        for orig_i, res in zip(idxs, res_list):
            if isinstance(res, dict) and "answers" in res:
                ans = res["answers"].get(qkey)
                if print_first_raw and not printed:
                    print(f"[glide] Raw sample answer dict for '{qkey}': {ans}", flush=True)
                    printed = True
                scores[orig_i] = extract_expected_score(ans, n_levels=n_levels)
                total_in_toks += int(res.get("usage", {}).get("input_tokens", 0))
    return scores, total_in_toks


def _base_dir():
    return os.environ.get("NANOCHAT_BASE_DIR", "/work/cs-433/troposphere/nanochat")


def _scores_dir():
    d = os.path.join(_base_dir(), "scores")
    os.makedirs(d, exist_ok=True)
    return d


def _load_glide_model(model_path: str, device: str):
    from glide import Glide
    import torch
    # Set current CUDA device before loading so each worker rank loads onto its own L40S cleanly
    if device.startswith("cuda:"):
        torch.cuda.set_device(int(device.split(":")[1]))
    try:
        return Glide.from_pretrained(model_path, device=device)
    except TypeError:
        return Glide.from_pretrained(model_path)


def _save_summary_and_meta(out_name: str, merged: pa.Table, total_in_toks: int, elapsed: float,
                           model_path: str, domain: str, eyeball_sample=None):
    out_path = os.path.join(_scores_dir(), f"{out_name}.parquet")
    pq.write_table(merged, out_path, compression="zstd")

    sc = merged["glide_score"].to_numpy()
    cl = merged["char_len"].to_numpy()
    valid = np.isfinite(sc)
    sc_v = sc[valid]
    cl_v = cl[valid]
    order = np.argsort(-sc_v)
    s_sorted = sc_v[order]
    c_sorted = cl_v[order]
    cum_tok = np.cumsum(c_sorted, dtype=np.float64) / 4.0
    n = len(s_sorted)

    tiers = {}
    for pct in (80, 75, 65, 50, 35, 25, 20, 15, 12, 10, 8, 5):
        k = max(1, int(round(n * pct / 100.0)))
        tiers[f"p{pct}"] = {
            "threshold": float(s_sorted[k - 1]),
            "docs": int(k),
            "est_tokens_M": round(float(cum_tok[k - 1]) / 1e6, 1),
        }

    data_flops = float(2.0 * GLIDE_9B_ACTIVE_PARAMS * total_in_toks)
    meta = {
        "name": out_name,
        "model": model_path,
        "domain": domain,
        "total_docs": int(n),
        "total_est_tokens_M": round(float(cum_tok[-1]) / 1e6, 1) if n > 0 else 0.0,
        "mean_score": round(float(np.mean(sc_v)), 4) if n > 0 else 0.0,
        "std_score": round(float(np.std(sc_v)), 4) if n > 0 else 0.0,
        "input_tokens_scored": int(total_in_toks),
        "data_flops": data_flops,
        "elapsed_sec": round(elapsed, 1),
        "tiers": tiers,
    }
    meta_path = os.path.join(_scores_dir(), f"{out_name}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n=== GLiDE-9B Summary: {out_name} (n={n:,}, mean={meta['mean_score']:.3f}, {elapsed:.1f}s, flops={data_flops:.3e}) ===", flush=True)
    for k, v in tiers.items():
        print(f"  Top-{k[1:]:>2s}% | cutoff={v['threshold']:.4f} | docs={v['docs']:>8,d} | est_tokens≈{v['est_tokens_M']:>6.1f}M", flush=True)
    if eyeball_sample:
        valid_eb = [x for x in eyeball_sample if math.isfinite(x[0])]
        print("=== Forensics Eyeball: Top-5 Highest GLiDE-9B Score (KEPT) ===", flush=True)
        for s, sn in sorted(valid_eb, key=lambda x: -x[0])[:5]:
            print(f"  [score={s:.3f}] {sn!r}", flush=True)
        print("=== Forensics Eyeball: Bottom-5 Lowest GLiDE-9B Score (DROPPED) ===", flush=True)
        for s, sn in sorted(valid_eb, key=lambda x: x[0])[:5]:
            print(f"  [score={s:.3f}] {sn!r}", flush=True)
    print(f"Saved -> {out_path} & {meta_path}\n", flush=True)


def _plain_sft_doc(row: dict) -> str:
    msgs = row.get("messages", [])
    parts = []
    for m in msgs:
        c = m.get("content", "")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.append("".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"))
    return "\n\n".join(parts)


def run_calibrate(args):
    t0 = time.time()
    qkey, questions, n_levels = load_rubric(args.rubrics, args.domain)
    model = _load_glide_model(args.model, args.device)
    rng = random.Random(42)

    # Gold catalog train anchors (NEVER data/val!)
    gold_texts = []
    sft_root = os.path.join(_base_dir(), "data", "sft")
    if args.domain == "math":
        with open(os.path.join(sft_root, "gsm8k", "train.jsonl"), "r", encoding="utf-8") as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
        rng.shuffle(rows)
        gold_texts = [_plain_sft_doc(r) for r in rows[: args.n_cal]]
        src_name = "finemath_clean"
    elif args.domain == "code":
        rows = []
        with open(os.path.join(sft_root, "mbpp", "train.jsonl"), "r", encoding="utf-8") as f:
            rows.extend(json.loads(ln) for ln in f if ln.strip())
        with open(os.path.join(sft_root, "tinygsm_exec", "train.jsonl"), "r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= 300:
                    break
                if ln.strip():
                    rows.append(json.loads(ln))
        rng.shuffle(rows)
        # Extract code body for clean comparison against CodeParrot files
        gold_texts = []
        for r in rows[: args.n_cal]:
            txt = _plain_sft_doc(r)
            if "```python" in txt:
                txt = txt.split("```python", 1)[1].split("```", 1)[0].strip()
            gold_texts.append(txt)
        src_name = "codeparrot_clean"
    else:
        src_name = "fineweb_clean"

    # Random pretrain catalog docs from built Step-1 clean source
    pths = sorted(glob.glob(os.path.join(_base_dir(), "data", src_name, "train", "*.parquet")))
    assert pths, f"Missing built source {src_name}"
    pf = pq.ParquetFile(pths[0])
    rand_pool = pf.read_row_group(0, columns=["text"]).column("text").to_pylist()
    rng.shuffle(rand_pool)
    rand_texts = rand_pool[: args.n_cal]

    print(f"[calibrate:{args.domain}] Scoring {len(gold_texts)} gold catalog-train vs {len(rand_texts)} random {src_name} docs...", flush=True)
    gold_sc, tok_g = score_texts_batched(model, gold_texts, args.domain, qkey, questions, n_levels,
                                         batch_size=args.batch_size, max_chars=args.max_chars, print_first_raw=True)
    rand_sc, tok_r = score_texts_batched(model, rand_texts, args.domain, qkey, questions, n_levels,
                                         batch_size=args.batch_size, max_chars=args.max_chars)

    def _fmt_hist(vals):
        v = [x for x in vals if math.isfinite(x)]
        if not v:
            return "empty"
        n = len(v)
        b0 = sum(1 for x in v if x < 1.0)
        b1 = sum(1 for x in v if 1.0 <= x < 2.0)
        b2 = sum(1 for x in v if 2.0 <= x < 3.0)
        b3 = sum(1 for x in v if 3.0 <= x < 4.0)
        b4 = sum(1 for x in v if x >= 4.0)
        return f"<1:{100*b0/n:4.1f}% | 1-2:{100*b1/n:4.1f}% | 2-3:{100*b2/n:4.1f}% | 3-4:{100*b3/n:4.1f}% | >=4:{100*b4/n:4.1f}% (n={n})"

    if gold_sc:
        auc = compute_roc_auc(gold_sc, rand_sc)
        print(f"\n=== CALIBRATION [{args.domain}] ({time.time()-t0:.1f}s, {len(gold_sc)+len(rand_sc)} docs, toks={tok_g+tok_r:,}) ===", flush=True)
        print(f"  Gold mean   = {np.nanmean(gold_sc):.3f} (std={np.nanstd(gold_sc):.3f}) | {_fmt_hist(gold_sc)}", flush=True)
        print(f"  Random mean = {np.nanmean(rand_sc):.3f} (std={np.nanstd(rand_sc):.3f}) | {_fmt_hist(rand_sc)}", flush=True)
        print(f"  ROC-AUC     = {auc:.4f} (target >= 0.85-0.90)", flush=True)
        gold_pairs = sorted(zip(gold_sc, gold_texts), key=lambda x: x[0] if math.isfinite(x[0]) else 1e9)
        print("=== Gold Catalog-Train: Bottom-5 Lowest Scored (inspect why not >=4!) ===", flush=True)
        for s, txt in gold_pairs[:5]:
            print(f"  [score={s:.3f}] {prepare_state_text(txt, args.domain, 220).replace(chr(10), ' ')!r}", flush=True)
    pairs = sorted(zip(rand_sc, rand_texts), key=lambda x: -x[0] if math.isfinite(x[0]) else -1e9)
    print(f"=== Random {src_name}: Top-5 Highest Scored ===", flush=True)
    for s, txt in pairs[:5]:
        print(f"  [score={s:.3f}] {prepare_state_text(txt, args.domain, 220).replace(chr(10), ' ')!r}", flush=True)
    print(f"=== Random {src_name}: Bottom-5 Lowest Scored ===", flush=True)
    for s, txt in pairs[-5:]:
        print(f"  [score={s:.3f}] {prepare_state_text(txt, args.domain, 220).replace(chr(10), ' ')!r}", flush=True)


def run_score_built(args):
    t0 = time.time()
    qkey, questions, n_levels = load_rubric(args.rubrics, args.domain)
    model = _load_glide_model(args.model, args.device)

    root = os.path.join(_base_dir(), "data", args.source)
    paths = sorted(glob.glob(os.path.join(root, "train", "*.parquet"))) + sorted(glob.glob(os.path.join(root, "val", "*.parquet")))
    assert paths, f"No parquet files found in {root}"
    total_all = sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
    print(f"[score_built] rank {args.rank}/{args.world_size} | {args.source} ({total_all:,} docs) | device={args.device}", flush=True)

    hashes, scores, char_lens = [], [], []
    eyeball = []
    total_in_toks = 0
    buf_h, buf_t, buf_c = [], [], []
    g_idx = 0

    def flush():
        nonlocal total_in_toks
        if not buf_t:
            return
        sc, toks = score_texts_batched(model, buf_t, args.domain, qkey, questions, n_levels,
                                       batch_size=args.batch_size, max_chars=args.max_chars,
                                       print_first_raw=(args.rank == 0 and len(scores) == 0))
        total_in_toks += toks
        hashes.extend(buf_h)
        scores.extend(sc)
        char_lens.extend(buf_c)
        if args.rank == 0 and len(eyeball) < 3000:
            for s, t in zip(sc, buf_t):
                if len(eyeball) < 3000:
                    eyeball.append((s, prepare_state_text(t, args.domain, 220).replace("\n", " ")))
        buf_h.clear(); buf_t.clear(); buf_c.clear()

    super_batch = max(args.batch_size * 32, 1024)
    next_log = 10000
    for path in paths:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for txt in texts:
                if args.max_docs and g_idx >= args.max_docs:
                    break
                if g_idx % args.world_size == args.rank:
                    buf_h.append(doc_hash8(txt))
                    buf_t.append(txt)
                    buf_c.append(len(txt))
                    if len(buf_t) >= super_batch:
                        flush()
                        if args.rank == 0 and len(scores) >= next_log:
                            dt = time.time() - t0
                            done_est = len(scores) * args.world_size
                            print(f"  [score_built] ~{done_est:,}/{total_all:,} ({100*done_est/max(total_all,1):.1f}%) | {done_est/dt:,.1f} docs/s", flush=True)
                            next_log += 10000
                g_idx += 1
    flush()

    out_name = args.out_name or f"{args.source}_glide9b"
    shards_dir = os.path.join(_scores_dir(), "shards", out_name)
    os.makedirs(shards_dir, exist_ok=True)
    part_path = os.path.join(shards_dir, f"rank_{args.rank:02d}_of_{args.world_size:02d}.parquet")
    tbl = pa.table({
        "doc_hash": pa.array(hashes, type=pa.binary(8)),
        "glide_score": pa.array(scores, type=pa.float32()),
        "char_len": pa.array(char_lens, type=pa.int32()),
    })
    pq.write_table(tbl, part_path, compression="zstd")
    meta_part = os.path.join(shards_dir, f"rank_{args.rank:02d}_of_{args.world_size:02d}.json")
    json.dump({"input_tokens": total_in_toks, "docs": len(scores), "elapsed_sec": round(time.time() - t0, 1)}, open(meta_part, "w"))
    print(f"[score_built] rank {args.rank} wrote {len(scores):,} docs -> {part_path} ({time.time()-t0:.1f}s)", flush=True)

    # If single-rank OR all ranks finished, merge cleanly
    if args.world_size == 1 or args.merge_now:
        _merge_dir(out_name, shards_dir, args.model, args.domain, time.time() - t0, eyeball)


def _apply_step1_math_filter(text: str) -> bool:
    """Exact mirror of my_filters.finemath_clean (keeps script standalone inside Python 3.12 venv_glide!)."""
    n = len(text)
    if n < 200 or n > 16000:
        return False
    if text.count("\\newcommand") >= 5 or text.count("\\renewcommand") >= 5:
        return False
    if sum(1 for c in text if c.isdigit()) < 4:
        return False
    low = text[:4000].lower()
    for term in (
        "cohomology", "homomorphism", "diffeomorphism", "homeomorphism", "isomorphism class",
        "banach space", "hilbert space", "lebesgue", "riemannian", "topological space",
        "galois group", "lie algebra", "sobolev", "measure space", "abelian category",
        "sheaf ", "functor", "hausdorff", "noetherian", "martingale", "hilbert-schmidt",
    ):
        if term in low:
            return False
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 10 and (1.0 - len(set(lines)) / len(lines)) > 0.45:
        return False
    return True


def run_score_hf(args):
    """Stream HF finemath-4plus shards via /scratch cache, apply Step-1 filter, score per-shard with GLiDE-9B."""
    from huggingface_hub import HfApi, hf_hub_download

    t0 = time.time()
    qkey, questions, n_levels = load_rubric(args.rubrics, args.domain)
    model = _load_glide_model(args.model, args.device)

    out_name = args.out_name or f"finemath64_clean_glide9b"
    shards_dir = os.path.join(_scores_dir(), "shards", out_name)
    os.makedirs(shards_dir, exist_ok=True)
    raw_cache = os.path.join(os.environ.get("HF_HOME", f"/scratch/{os.environ.get('USER','tmp')}/hf_cache"), "raw_shards")
    os.makedirs(raw_cache, exist_ok=True)

    # Discover exact HF parquet files for finemath-4plus (64 shards)
    api = HfApi()
    repo_files = sorted(f for f in api.list_repo_files("HuggingFaceTB/finemath", repo_type="dataset")
                        if f.startswith("finemath-4plus/") and f.endswith(".parquet"))
    assert repo_files, "Failed to list HuggingFaceTB/finemath finemath-4plus parquet files"

    start_s = args.start_shard
    end_s = min(args.end_shard, len(repo_files)) if args.end_shard > 0 else len(repo_files)
    my_shards = [si for si in range(start_s, end_s) if (si - start_s) % args.world_size == args.rank]
    print(f"[score_hf] rank {args.rank}/{args.world_size} | shards [{start_s}..{end_s}) -> {len(my_shards)} shards on {args.device}", flush=True)

    for si in my_shards:
        part_path = os.path.join(shards_dir, f"shard_{si:03d}.parquet")
        meta_part = os.path.join(shards_dir, f"shard_{si:03d}.json")
        if os.path.exists(part_path) and os.path.exists(meta_part) and not args.force:
            print(f"  [shard {si:03d}] already exists -> skipping", flush=True)
            continue

        st0 = time.time()
        local_pq = hf_hub_download("HuggingFaceTB/finemath", filename=repo_files[si], repo_type="dataset", local_dir=raw_cache)
        pf = pq.ParquetFile(local_pq)

        hashes, scores, char_lens = [], [], []
        seen_head = set()  # intra-shard SEO template near-dedup
        buf_h, buf_t, buf_c = [], [], []
        shard_in_toks = 0

        def flush_s():
            nonlocal shard_in_toks
            if not buf_t:
                return
            sc, toks = score_texts_batched(model, buf_t, args.domain, qkey, questions, n_levels,
                                           batch_size=args.batch_size, max_chars=args.max_chars)
            shard_in_toks += toks
            hashes.extend(buf_h); scores.extend(sc); char_lens.extend(buf_c)
            buf_h.clear(); buf_t.clear(); buf_c.clear()

        super_batch = max(args.batch_size * 32, 1024)
        next_log = 20000
        for rg in range(pf.num_row_groups):
            texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            for txt in texts:
                if not txt or not _apply_step1_math_filter(txt):
                    continue
                head_key = hashlib.blake2b(" ".join(txt[:200].lower().split())[:140].encode("utf-8"), digest_size=8).digest()
                if head_key in seen_head:
                    continue
                seen_head.add(head_key)
                buf_h.append(doc_hash8(txt))
                buf_t.append(txt)
                buf_c.append(len(txt))
                if len(buf_t) >= super_batch:
                    flush_s()
                    if len(scores) >= next_log:
                        dt = time.time() - st0
                        print(f"    [shard {si:03d}] {len(scores):,} docs ({len(scores)/max(dt,0.1):.1f} docs/s)", flush=True)
                        next_log += 20000
        flush_s()

        tbl = pa.table({
            "doc_hash": pa.array(hashes, type=pa.binary(8)),
            "glide_score": pa.array(scores, type=pa.float32()),
            "char_len": pa.array(char_lens, type=pa.int32()),
        })
        pq.write_table(tbl, part_path, compression="zstd")
        json.dump({"shard": si, "docs": len(scores), "input_tokens": shard_in_toks, "elapsed_sec": round(time.time() - st0, 1)}, open(meta_part, "w"))
        dt = time.time() - st0
        print(f"  [shard {si:03d}] {len(scores):,} docs scored in {dt:.1f}s ({len(scores)/max(dt,0.1):.0f} docs/s) | mean={np.nanmean(scores):.3f}", flush=True)


def _merge_dir(out_name: str, shards_dir: str, model_path: str, domain: str, elapsed: float, eyeball=None):
    pq_files = sorted(glob.glob(os.path.join(shards_dir, "*.parquet")))
    assert pq_files, f"No shard parquets found in {shards_dir}"
    tables = [pq.read_table(p) for p in pq_files]
    merged = pa.concat_tables(tables)
    total_toks = 0
    for jf in sorted(glob.glob(os.path.join(shards_dir, "*.json"))):
        total_toks += int(json.load(open(jf)).get("input_tokens", 0))
    _save_summary_and_meta(out_name, merged, total_toks, elapsed, model_path, domain, eyeball)


def main():
    parser = argparse.ArgumentParser(description="Direct fastino/GLiDE-9B Multi-Shard Data Scorer")
    parser.add_argument("--mode", required=True, choices=["calibrate", "score_built", "score_hf", "merge_shards"])
    parser.add_argument("--domain", required=True, choices=["math", "code", "web"])
    parser.add_argument("--model", type=str, default=f"/scratch/{os.environ.get('USER','jouneau')}/GLiDE-9B")
    parser.add_argument("--rubrics", type=str, default="configs/rubrics.json")
    parser.add_argument("--source", type=str, default="codeparrot_clean")
    parser.add_argument("--out-name", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=2400)
    parser.add_argument("--n-cal", type=int, default=150)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=64)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--merge-now", action="store_true")
    args = parser.parse_args()

    if args.mode == "calibrate":
        run_calibrate(args)
    elif args.mode == "score_built":
        run_score_built(args)
    elif args.mode == "score_hf":
        run_score_hf(args)
    elif args.mode == "merge_shards":
        out_name = args.out_name or f"{args.source}_glide9b"
        shards_dir = os.path.join(_scores_dir(), "shards", out_name)
        _merge_dir(out_name, shards_dir, args.model, args.domain, 0.0)


if __name__ == "__main__":
    main()
