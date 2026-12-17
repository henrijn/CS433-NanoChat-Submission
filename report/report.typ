// NanoChat | CS-433 — self-contained source, no packages or external files.
// Compile with: typst compile report.typ report.pdf
#set document(
  title: "NanoChat: Training for Math and Code Under a Fixed Compute Budget",
  author: ("Henri Jouneau", "Vadim El Guedj", "Gustave Charles-Saigne"),
)
#let sea = rgb("#06636d")
#let rust = rgb("#b73d18")
#let rule = rgb("#b9c9cb")
#set page(paper: "a4", margin: (x: 15.5mm, top: 15.5mm, bottom: 16.5mm), numbering: "1")
#set text(font: "Libertinus Serif", lang: "en", size: 10pt, hyphenate: true)
#set par(justify: true, leading: 0.50em, spacing: 0.70em)
#set math.equation(numbering: none)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.83em)
#show heading.where(level: 1): it => block(width: 100%, above: 10pt, below: 8pt)[
  #align(center, text(11pt, hyphenate: false, weight: "semibold", smallcaps(it.body)))
]
#show heading.where(level: 2): it => block(width: 100%, above: 7pt, below: 3pt)[
  #text(10pt, hyphenate: false, style: "italic", weight: "semibold", it.body)
]
#let best(body) = text(fill: sea, weight: "bold", body)
#let pair(left-col, right-col) = grid(columns: (1fr, 1fr), gutter: 6mm, left-col, right-col)
#let section(name) = heading(level: 1, name)
#let subsec(name) = heading(level: 2, name)
#let tab(caption, n, cells, widths: none, size: 8.55pt, pad: 2.25pt) = {
  set text(size)
  set par(leading: 0.38em, justify: false)
  block(width: 100%, above: 7pt, below: 7pt, breakable: false)[
    #align(center)[
      #counter("tables").step()#context smallcaps[Table #counter("tables").display("I")]
      #v(2pt)
      #caption
    ]
    #v(1.5pt)
    #table(
      columns: if widths != none {widths} else if n >= 6 { (2.45fr,) + (1fr,) * (n - 1) } else { (1fr,) + (auto,) * (n - 1) },
      align: (x, y) => if x == 0 { left } else { right },
      inset: (x: 2.8pt, y: pad),
      fill: (x, y) => if y == 0 {rgb("#edf3f4")},
      stroke: none,
      table.hline(stroke: 0.65pt + sea),
      ..cells,
      table.hline(stroke: 0.65pt + sea),
    )
  ]
}
#let divider = table.hline(stroke: 0.4pt + rule)
#let chart(body, caption) = block(above: 6pt, below: 7pt, breakable: false)[
  #align(center, body)
  #v(2pt)
  #set text(8.55pt)
  #set par(leading: 0.4em, justify: false)
  #counter("plots").step()*Fig. #context counter("plots").display().* #caption
]

// Plot data: target BPB, SFT pass@16, greedy RL score, MoE at depth eight.
#let samples = (
  (0.71903, 57.5, 29.21, false),
  (0.78534, 43.75, 17.05, false),
  (0.68893, 62.5, 32.47, true),
  (0.70183, 62.5, 27.16, false),
  (0.68656, 57.5, 23.95, true),
  (0.70083, 59.375, 28.23, false),
  (0.68587, 58.125, 24.28, false),
  (0.69498, 61.25, 30.44, false),
  (0.70852, 52.5, 26.58, false),
  (0.7203, 55.0, 26.52, false),
  (0.69481, 59.375, 29.04, false),
  (0.70958, 53.75, 25.06, false),
  (0.70407, 56.25, 27.02, false),
  (0.68877, 58.125, 22.43, true),
)
#let calc_full = ((0.5, 53.5), (1.5, 58.5), (15.5, 58.0), (12.0, 50.0), (2.0, 56.0))
#let calc_ctrl = ((67.0, 83.0), (59.0, 76.5), (39.5, 68.5), (40.5, 68.5), (47.5, 59.5))
#let calc_q50 = ((64.0, 79.5), (58.0, 78.0), (62.0, 77.5))
#let rl_unres = ((0, 43.91), (50, 47.40), (100, 47.05), (150, 47.66), (200, 47.26), (250, 47.47), (300, 47.27))
#let rl_q50_5m = ((0, 44.41), (50, 49.35), (100, 51.93), (150, 51.69), (200, 51.93), (250, 52.85), (300, 51.90), (350, 51.92))
#let rl_rebuilt = ((0, 38.72), (50, 43.59), (100, 46.62), (150, 51.73), (200, 50.22), (250, 48.97), (300, 51.23), (350, 52.21))

// Charts use native vector marks and selectable text.
#let mark(x, y, color) = place(top + left, dx: x - 2pt, dy: y - 2pt, circle(radius: 2pt, fill: color))
#let tick(x, y, body, w: 26pt) = place(top + left, dx: x - w / 2, dy: y - 2.5pt, box(width: w, align(center, body)))
#let scatter(i, lo, hi, ticks, title, corr) = block(width: 117pt, height: 112pt, {
  set text(7.5pt)
  let xx(t) = 16pt + 96pt * (t - lo) / (hi - lo)
  let yy(s) = 89pt - (s - 15) * 4.1pt
  tick(61pt, 5pt, [*RL score* ($rho$ = #corr)], w: 110pt)
  for s in (16, 20, 24, 28, 32) {
    place(top + left, dx: 16pt, dy: yy(s), line(length: 96pt, stroke: 0.45pt + rule))
    tick(7pt, yy(s), str(s), w: 12pt)
  }
  for t in ticks { tick(xx(t), 94pt, str(t)) }
  for row in samples { mark(xx(row.at(i)), yy(row.at(2)), if row.last() {rust} else {sea}) }
  tick(63pt, 106pt, title, w: 106pt)
})
#let predictors = grid(columns: (117pt, 117pt), gutter: 6pt,
  scatter(0, 0.68, 0.79, (0.69, 0.73, 0.77), [Target BPB], [−0.03]),
  scatter(1, 42, 64, (45, 50, 55, 60), [SFT pass\@16 (%)], [0.63]),
)
#let calc_panel = block(width: 116pt, height: 114pt, {
  set text(7.2pt)
  let xx(c) = 16pt + 94pt * c / 75
  let yy(a) = 90pt - (a - 48) * 1.9pt
  tick(62pt, 5pt, [*a · Arith. vs. tool use*], w: 112pt)
  for a in (50, 60, 70, 80, 90) {
    place(top + left, dx: 16pt, dy: yy(a), line(length: 94pt, stroke: 0.45pt + rule))
    tick(7pt, yy(a), str(a), w: 12pt)
  }
  for c in (0, 25, 50, 75) { tick(xx(c), 95pt, str(c)) }
  place(top + left, line(start: (xx(0), yy(54.7)), end: (xx(75), yy(83.6)), stroke: (paint: gray, thickness: 0.75pt, dash: "dashed")))
  for (c, a) in calc_ctrl { mark(xx(c), yy(a), gray) }
  for (c, a) in calc_full { mark(xx(c), yy(a), rust) }
  for (c, a) in calc_q50 { mark(xx(c), yy(a), sea) }
  tick(44pt, yy(51), text(6.5pt, fill: rust)[Full MM], w: 36pt)
  tick(88pt, yy(71.5), text(6.5pt, fill: sea)[*$q <= 50$*], w: 36pt)
  tick(63pt, 107pt, [Calculator call rate %], w: 108pt)
})
#let rl_panel = block(width: 116pt, height: 114pt, {
  set text(7.2pt)
  let xx(t) = 16pt + 94pt * t / 350
  let yy(s) = 90pt - (s - 38) * 4.7pt
  tick(62pt, 5pt, [*b · 10-layer RL curves*], w: 112pt)
  for s in (40, 44, 48, 52) {
    place(top + left, dx: 16pt, dy: yy(s), line(length: 94pt, stroke: 0.45pt + rule))
    tick(7pt, yy(s), str(s), w: 12pt)
  }
  for t in (0, 100, 200, 350) { tick(xx(t), 95pt, if t == 0 { "SFT" } else { str(t) }, w: 18pt) }
  for (pts, st) in (
    (rl_unres, (paint: gray, thickness: 0.95pt, dash: "dashed")),
    (rl_q50_5m, 1.2pt + sea),
    (rl_rebuilt, 1.0pt + rust),
  ) {
    for (i, pt) in pts.enumerate() {
      if i > 0 {
        let (u, v) = pts.at(i - 1)
        place(top + left, line(start: (xx(u), yy(v)), end: (xx(pt.at(0)), yy(pt.at(1))), stroke: st))
      }
    }
  }
  mark(xx(350), yy(52.21), rust)
  tick(82pt, yy(53.6), text(6.5pt, fill: sea)[*$q<=50$, 5M*], w: 50pt)
  tick(85pt, yy(45.6), text(6.5pt, fill: gray)[Unres. 3M], w: 46pt)
  tick(66pt, yy(40.8), text(6.5pt, fill: rust)[Rebuild S1], w: 46pt)
  tick(63pt, 107pt, [RL update], w: 90pt)
})
#let trajectory = grid(columns: (116pt, 116pt), gutter: 6pt, calc_panel, rl_panel)



// Compare the same audited checkpoints in each series (Table XIX).
#let coverage = block(width: 238pt, height: 90pt, {
  set text(7.5pt)
  let xx(v) = 39pt + 1.14pt * v
  let rows = (
    ("Arith", 77.5, 79.5, 98.5, 99.5),
    ("GSM8K", 45.6, 53.7, 78, 86),
    ("PyMath", 76.5, 80, 97, 98),
    ("MBPP", 8.8, 14.3, 21, 23),
  )
  for v in (0,25,50,75,100) {
    place(top + left, dx: xx(v), dy: 13pt, line(angle: 90deg, length: 72pt, stroke: 0.4pt + rule))
    tick(xx(v), 5pt, str(v))
  }
  tick(178pt,5pt,text(fill: sea)[*Greedy*],w: 39pt)
  tick(219pt,5pt,text(fill: rust)[*pass\@16*],w: 39pt)
  for (i,row) in rows.enumerate() {
    let (name,a,b,c,d) = row
    let y = 21pt + 18pt * i
    tick(16pt,y,name,w: 34pt)
    for (lo,hi,ink,x) in ((a,b,sea,178pt),(c,d,rust,219pt)) {
      place(top + left, line(start: (xx(lo),y),end: (xx(hi),y),stroke: 2.3pt + ink))
      mark(xx(lo),y,ink)
      mark(xx(hi),y,ink)
      tick(x,y,text(7pt,fill: ink)[#lo–#hi],w: 40pt)
    }
  }
})

// Each panel compares models across data and architecture choices.
#let panel(title, rows, maxval) = block(width: 239pt, height: (17 + 14 * rows.len()) * 1pt, {
  set text(8.2pt)
  place(top + left, text(weight: "bold", title))
  for (i,row) in rows.enumerate() {
    let (name, value, ink) = row
    let y = (15 + 14 * i) * 1pt
    place(top + left, dy: y, name)
    place(top + left, dx: 85pt, dy: y + 0.5pt, rect(width: 122pt, height: 6.5pt, fill: rgb("#edf2f3")))
    place(top + left, dx: 85pt, dy: y + 0.5pt, rect(width: 122pt * value / maxval, height: 6.5pt, fill: ink))
    place(top + right, dy: y, text(weight: "bold", str(value)))
  }
})
#let comparison = pair(
  panel([(a) Data selection: BETR vs. GLiDE], (
    ("Dense 8L · BETR",26.58,gray),
    ("Dense 8L · GLiDE",30.58,sea),
    ("Sparse 8L · BETR",29.31,gray),
    ("Sparse 8L · GLiDE",36.79,sea),
    ("Dense 10L · BETR",39.11,gray),
    ("Dense 10L · GLiDE",45.51,rust),
  ), 50),
  panel([(b) Architecture tweaks & depth], (
    ("Dense 8L (15%)",26.58,gray),
    ("VE+Engram (15%)",30.44,sea),
    ("MoE-8 (15%)",32.47,sea),
    ("Dense 12L (94%)",39.73,gray),
    ("Dense 10L (94%)",45.51,sea),
    ("Sparse 10L (94%)",46.56,rust),
  ), 50),
)

// GLiDE-9B calibration score distributions (n=150 gold SFT vs n=150 random pretrain).
#let dist_panel(title, pre_vals, sft_vals) = block(width: 239pt, height: 118pt, {
  set text(7.2pt)
  let labels = ("<1", "1–2", "2–3", "3–4", "≥4")
  let base_y = 96pt
  let scale = 0.72pt
  place(top + left, text(8.2pt, weight: "bold", title))
  // Horizontal gridlines
  for pct in (0, 25, 50, 75, 100) {
    let y = base_y - pct * scale
    place(top + left, dx: 20pt, dy: y, line(length: 214pt, stroke: 0.4pt + rule))
    tick(9pt, y, str(pct), w: 16pt)
  }
  // Cutoff line at score = 3.0 (between bucket 2 and bucket 3)
  let cut_x = 20pt + 3 * 42pt + 2pt
  place(top + left, dx: cut_x, dy: 20pt, line(angle: 90deg, length: 76pt, stroke: (paint: gray, thickness: 0.7pt, dash: "dashed")))
  tick(cut_x + 16pt, 19pt, text(6.8pt, fill: gray)[cutoff 3.0], w: 34pt)
  // Grouped bars
  for (i, lab) in labels.enumerate() {
    let cx = 20pt + 21pt + i * 42pt
    let pv = pre_vals.at(i)
    let sv = sft_vals.at(i)
    let ph = pv * scale
    let sh = sv * scale
    if ph > 0pt {
      place(top + left, dx: cx - 13pt, dy: base_y - ph, rect(width: 12pt, height: ph, fill: sea))
    }
    if sh > 0pt {
      place(top + left, dx: cx + 1pt, dy: base_y - sh, rect(width: 12pt, height: sh, fill: rust))
    }
    if pv >= 2.0 {
      tick(cx - 7pt, base_y - ph - 5.5pt, text(6.4pt, fill: sea)[#calc.round(pv, digits: 1)], w: 20pt)
    }
    if sv >= 0.5 {
      tick(cx + 7pt, base_y - sh - 5.5pt, text(6.4pt, fill: rust)[#calc.round(sv, digits: 1)], w: 20pt)
    }
    tick(cx, 103pt, lab, w: 24pt)
  }
  tick(127pt, 113pt, [GLiDE-9B score bucket (% of documents)], w: 160pt)
})
#let glide_dist = block(width: 100%, {
  pair(
    dist_panel([(a) Math: FineMath vs. GSM8K SFT (AUC 0.996)], (5.3, 45.3, 30.0, 16.0, 3.3), (0.0, 0.0, 0.0, 0.7, 99.3)),
    dist_panel([(b) Code: CodeParrot vs. MBPP/TinyGSM SFT (AUC 0.998)], (0.7, 74.7, 22.0, 2.0, 0.7), (0.0, 0.0, 0.0, 21.3, 78.7)),
  )
  v(2pt)
  align(center, text(7.5pt)[
    #box(width: 7pt, height: 7pt, fill: sea) Random pretrain pool #h(12pt)
    #box(width: 7pt, height: 7pt, fill: rust) Gold SFT catalog-train
  ])
})

#align(center)[
  #set par(leading: 9pt)
  #text(size: 22pt)[NanoChat: Training for Math and Code \
    Under a Fixed Compute Budget]
  #v(6pt)
  #text(size: 11.5pt)[Henri Jouneau #h(13pt) Vadim El Guedj #h(13pt) Gustave Charles-Saigne]
]
#v(10pt)

#columns(2, gutter: 6mm)[
#block(below: 8pt)[#set text(9.2pt, weight: "semibold")
_Abstract_ — We train a math-and-code language model from scratch under a $3 times 10^(18)$-FLOP budget, raising greedy validation accuracy from the 8.87 baseline to 52.21 at 96.3% of budget (76.0 Arithmetic, 49.7 GSM8K Easy, 75.5 Python Math, 7.7 MBPP Easy). Using 15%-budget screens to guide full-scale choices, we combine rubric-based GLiDE-9B math filtering and Python AST curation with a two-stage curriculum. To raise capacity per FLOP without starving token exposure, we train a 10-layer sparse Transformer with 16-expert top-2 MoE, all-layer value embeddings, and Engram memory on 5.41B tokens. Auditing post-training failure modes further uncovers three SFT RL interactions—floor-division amplification, calculator suppression by plain-text arithmetic, and negative-answer bias—whose targeted filters lift scores by over five points under 5M math and 12M code RL tokens.]


#section([I. Introduction & Methodology])
The goal of this project is to train a small language model from scratch under a strict compute budget of $C_"pre" + C_"SFT" + C_"RL" <= B = 3 times 10^(18)$ FLOPs to maximize accuracy on four math and Python benchmarks: Arithmetic @brown2020gpt3, GSM8K Easy @cobbe2021gsm8k, Python Math @koncel2016mawps @gao2023pal, and MBPP Easy @austin2021mbpp. With accuracies in percent, the final score is
$ S = (A + G + P + M) / 4, $
(the course baseline scores 8.87 using 35.2% of $B$). The task enforces strict constraints: all training data must be unmodified selections from the fixed catalog (no synthetic or rewritten text) and the BPE tokenizer, Muon/AdamW optimizers, zero-shot greedy solver with calculator access, and GRPO RL pipeline (where we choose only math and code token budgets) are fixed.

*Staged workflow.* Rather than tuning every lever simultaneously, we optimized the pipeline in three sequential stages: data curation first, pretraining scale and architecture second and then post-training (SFT and RL). We ran experiments on EPFL SCITAS L40S GPUs, while all model comparisons are reported strictly in hardware-independent FLOPs.

*Pretraining screen ($0.15B -> 1.0B$).* Because full-budget pretraining is expensive, we evaluated our data filters, data mix, and architecture tweaks with configurations using only 15% of $B$ (mostly eight layers) in controlled one-factor-at-a-time trials. We promoted the strongest candidates alongside dense controls into a full-budget beam (93–96% of $B$) to verify which proxy gains actually transfer at scale (Section III).

*Evaluation metrics.* Relying solely on greedy validation accuracy for model selection is misleading: the small number of validation questions creates high variance (repeating RL from the same SFT checkpoint varies by $approx 1.5$ points SD, and SFT shuffle seeds vary even more), and because exact-match accuracy often sits near zero at small scale (e.g., on MBPP), it fails to reflect real learning progress and risks overfitting to validation luck.

We therefore tracked complementary signals. First, bits per byte (BPB), the negative log likelihood in bits divided by scored bytes, is smooth and low-variance on both held-out mixture text (evaluation BPB) and pre-SFT held-out GSM8K, TinyGSM, and MBPP solutions (target BPB). While BPB is a reliable sanity check for optimization, lower BPB did not translate into higher final scores after RL: across 14 small-budget architectures, both target BPB ($rho=-0.03$) and SFT validation BPB ($rho=-0.08$) had near-zero rank correlation with post-RL accuracy, because token-level loss does not measure whether the model actually solves a problem end-to-end. Second, we paired BPB with post-SFT greedy accuracy ($rho=0.70$) and pass\@16 ($rho=0.63$, the share of prompts solved at least once in 16 samples at temperature one). Because RL updates require mixed successes and failures across 16 rollouts, pass\@16 directly measures RL headroom (sampling was diagnostic only).

*Full-scale post-training.* Once the best full-budget pretraining checkpoint was locked, SFT and RL cost under 4% of $B$, allowing direct iteration at full scale and avoiding proxy mismatch. On shared base weights, we compared SFT/RL recipes by averaging scores over the second half of RL (saved every 25 updates) across three independent SFT shuffle seeds, then rebuilt the final pipeline from scratch and report all three seeds separately.

#section([II. Data Curation & Decontamination])
#subsec([A. Pretraining Data])
*Sources.* All pretraining text consists of unmodified selections from the three catalog corpora: six shards of FineWeb @penedo2024fineweb (general web text), 64 shards of FineMath-4+ @benallal2025smollm2 (educational math web pages), and ten shards of CodeParrot (GitHub Python files). 

*First-pass prefiltering.* We first applied zero-FLOP hygiene and syntax filters and evaluated each in isolation at 15% of $B$ (depth 8, 50/30/20 mix, vs. all-raw baseline: 15.92 SFT, 16.02 RL) using post-SFT, pass\@16, and RL metrics. Cleaning FineWeb (`fineweb_clean`: English score $>= 0.90$, URL/boilerplate filtering, and fast window near-deduplication) lifted RL by *+3.46 points* (19.48) and arithmetic pass\@16 from 70% to 77.5%. For CodeParrot, we built two deterministic Python 3 AST tiers: a broad stage-one pool (`codeparrot_clean`, $approx 460$M tokens: valid `ast.parse`, dropping Python 2, auto-generated files, and files without `def`), which added *+2.91 points* RL (18.93) across all subsets, and a stricter stage-two algorithmic pool (`codeparrot_algo` $approx 85$M tokens: concise self-contained functions with explicit `return` statements and no web, GUI, or ML framework imports). By contrast, heuristic math filtering (`finemath_clean`: stripping LaTeX macro dumps, graduate jargon, and digit-poor scrapes) hurt all three signals when used alone, SFT dropped to 14.35, GSM8K pass\@16 fell from 65% to 50%, and RL fell *1.43 points* (14.59) showing that coarse rules discard useful math and motivating model-based selection.

*Second-pass filtering.* Under a strict FLOP budget, removing surface noise is not enough: pretraining tokens must also be selected for direct relevance to the target math and code reasoning tasks. We first tested target-aligned selection using BETR @mizrahi2025betr (embedding similarity to SFT training sets) alongside gradient-similarity and excess-loss filters. While BETR improved over raw data (26.58 RL on dense depth-8), these methods match surface topic or token statistics rather than reasoning quality, still letting through noisy scrapes, shallow problem lists without worked solutions, and boilerplate code. To judge reasoning quality directly, we applied GLiDE-9B @allahyar2026glide, a compact open-weight decision model distilled from reasoning teachers that scores documents in a single pass against a 0–5 quality rubric (Appendix E), to both FineMath-4+ and CodeParrot. In calibration (150 gold SFT train vs. 150 random pretrain docs), this rubric achieved 0.996 ROC-AUC on math discarding *80.7%* of FineMath-4+ below 3.0 while retaining *100%* of GSM8K SFT (99.3% $>= 4.0$) and 0.998 ROC-AUC on code, discarding *97.3%* of CodeParrot below 3.0 while retaining *100%* of MBPP/TinyGSM SFT (Appendix E, Fig. 5). On all 64 FineMath-4+ shards (5.96 million clean docs, 6.03 billion input tokens, declared $C_"data" = 8.351 times 10^(19)$ FLOPs), retaining the top 20% (score $>= 3.04$, 1.19 million docs) for stage one and top 10% ($>= 3.52$, 596,000 docs) for stage two outperformed BETR on both SFT and RL: *20.10 to 23.71 SFT / 26.58 to 30.58 RL* (+4.00) on dense depth-8, *24.00 to 29.14 SFT / 29.31 to 36.79 RL* (+7.48) on sparse depth-8 (Fig. 1a), and *39.11 to 45.51 RL* (+6.40) at full-budget dense depth-10. On CodeParrot, GLiDE-9B gained 1.12 points at depth 8 but lost about 4.4 points at depth 10, so we kept the two deterministic AST tiers (`codeparrot_clean` and `codeparrot_algo`) instead.

*Data mix and curriculum.* Rather than a static ratio, we used a two-stage curriculum shifting from broad coverage during constant learning rate (first 75%) to top-10% GLiDE math and algorithmic Python during learning-rate decay (last 25%, Table I). In RegMix-inspired @liu2024regmix screening at 15% of $B$, a 15/35/50 mix (80/20 split) reached 21.56 SFT / 22.59 RL, while 25/30/45 (75/25 split) scored 20.41 RL while achieving the lowest held-out target BPB on the fixed backbone (0.696 vs. 0.702) and stronger MBPP SFT coverage under the 75/25 decay split. We selected 25/30/45 to preserve web foundations once paired with GLiDE math, giving an overall pretraining exposure of 21.25% web, 35.00% math, and 43.75% code.

#tab([Pretraining curriculum. Shares refer to tokens within each stage.], 4, (
  [#strong[Source]], [#strong[First 75%]], [#strong[Last 25%]], [#align(left)[#strong[Selection change]]],
  divider,
  [FineWeb], [25%], [10%], [#align(left)[Same cleaned pool]],
  [FineMath], [30%], [50%], [#align(left)[GLiDE top 20% to top 10%]],
  [CodeParrot], [45%], [40%], [#align(left)[Broad to stricter AST filter]],
))

#subsec([B. Post-Training Data])
*Sources.* Supervised fine-tuning selects unmodified demonstrations from GSM8K, MetaMathQA @yu2023metamath, TinyGSM @liu2023tinygsm, MBPP, Magicoder @wei2023magicoder, and a 23,000-row SmolTalk prefix, while fixed RL draws prompts from GSM8K, TinyGSM, and MBPP.

*Filtering.* Each filter enforces an execution or format guarantee analyzed in Section IV: AST-valid pure-Python Magicoder functions, TinyGSM programs verified under a deterministic 100,000-event Python trace limit without floor division plus an eight-layer LESS @xia2024less Stage-2 ranking, concise MetaMathQA solutions with numbers at most 50, and the 80 negative-answer examples across MetaMathQA and GSM8K.

#subsec([C. Decontamination])
Before splitting, the fixed pipeline deduplicates documents across all pretraining and post-training sources and strips exact matches to validation prompts (416 prompts indexed by 13-word spans, 20 by 8-word spans, and 202 in full). This removes verbatim leakage but can miss paraphrases (Appendices B–C).

#section([III. Pretraining & Architectural Tweaks])
#place(top, scope: "parent", float: true, clearance: 8pt)[
  #chart(comparison, [Greedy validation scores (%) on a shared 0–50 scale. All 15%-$B$ runs (8L) use 3M/3M RL and all $approx$94%-$B$ runs (10L/12L) use 8M/12M RL. Panel (a) isolates BETR vs. GLiDE across three matched backbones; panel (b) compares isolated sparse tweaks at 15% $B$ and full-budget depth plus combined sparse architecture (`Sparse 10L`: MoE-16 + all-layer VE + Engram-16 + MHA). Final post-training reaches 52.21 (Table III).])
]
*Dense tweaks at 15% of $B$.* We first screened isolated dense architectural tweaks at 15% of $B$ against the depth-8 dense baseline (20.10 SFT, 26.58 RL, Table V). Standard modifications yielded little standalone gain: SwiGLU (25.06 RL, $-1.52$) and U-Net skips (26.52 RL, $-0.06$) did not improve over the control, while Skips + SwiGLU (27.16 RL, $+0.58$) and gated attention (27.02 RL, $+0.44$) were marginal. Pairing gated attention with attention residuals collapsed to 17.05 RL ($-9.53$). A deeper, narrower 12-layer grouped-query attention (GQA) layout gained *+2.63 points* (22.42 SFT, 29.21 RL).

*Parameters per FLOP: MoE and Engram.* Since dense tweaks gave limited returns, we targeted the core fixed-FLOP bottleneck: dense models face a tight trade-off between stored knowledge (parameter count) and tokens seen. To raise parameters per FLOP, we tested two sparse mechanisms and mapped their saturation points (Table V). First, DeepSeek-style Mixture of Experts (MoE) @dai2024deepseekmoe pairs one shared expert with $E$ routed experts (top-$k$ active per token). At 15% of $B$, MoE-8 (top-2) was our top single ablation, adding *+5.89 points* (25.55 SFT, 32.47 RL, 62.5% pass\@16). Scaling further to MoE-16 (top-2) saturated on the small token budget and dropped to 23.95 RL ($-2.63$, or 22.43 with top-4) despite lower BPB (0.687), because 16 experts under-train on limited tokens. At full budget (5.41B tokens), each expert receives sufficient exposure for MoE-16 to shine. Second, all-layer value embeddings (VE) paired with Engram conditional memory @cheng2026engram retrieve $K$ context-gated vectors per token ID on odd layers (width 256), offloading static patterns to lookup tables at negligible FLOPs. Sweeping $K in {8, 16, 32}$ peaked cleanly at VE + Engram-16 (*+3.86 points*, 23.69 SFT, 30.44 RL), outperforming both Engram-8 (28.23 RL, $+1.65$) and Engram-32 (29.04 RL, $+2.46$).

*Combining data and sparse capacity.* Combining sparse capacity (MoE-8, all-layer VE, Engram-16, and GQA) with GLiDE-9B math at 15% of $B$ lifted accuracy from 26.58 (Dense BETR) to *36.79 RL* (29.14 SFT, Fig. 1a). 

*Capacity vs. tokens at full budget.* At $approx$94% of $B$, choosing backbone depth directly trades parameter capacity against training tokens seen (Fig. 1b). Dense depth-8 sees the most tokens but lacks capacity (12.66 RL), while depth-12 trades away too many tokens (39.73 RL). Dense depth-10 hit the optimum (45.51 RL, also beating 10-layer BETR at 39.11), yet still solved only 2/91 MBPP tasks (2.20%). Adding sparse capacity at depth 10 multiplied total parameters *$5.8 times$* (196M to 1,135M, including 671M in Engram tables) for just *+3.1%* FLOPs/token ($5.15 times 10^8$ vs. $4.99 times 10^8$), raising SFT from 32.83 to 43.47, RL to 46.56, and unlocking MBPP (9.89%, 9/91 solved). Notably, GQA did *not* transfer from 15% to 100% of $B$: in three-seed comparisons, full 5-head MHA averaged *47.25* versus 44.55 for GQA with memory and 44.22 without.

*Final backbone and schedule.* Our submitted 10-layer model uses width 640, five MHA heads (no GQA), 1,024-token context, one shared plus 16 routed experts (top-2), all-layer VE, and Engram-16 on odd layers 1–9. Grouping tokens by expert with GPU `argsort` and `bincount` eliminates per-expert CPU synchronizations ($approx$3.3$times$ faster with zero numerical difference). With Muon and AdamW (batch size 512), we warmed up for 40 of 7,737 constant-LR steps and decayed linearly for 2,579 steps with optimizer state preserved (5.409B tokens, 92.86% of $B$).

#section([IV. Post-Training: SFT & RL])
#subsec([A. Two-Stage Supervised Fine-Tuning])
Post-training turns the base model into a solver that writes executable Python on code tasks and calls the built-in calculator on math tasks, using under 4% of $B$. We split SFT into a broad first stage over all six curated sources to build general coding and algebraic planning, followed by a 15-update second stage with a fresh optimizer focused on GSM8K, MBPP, and LESS-selected TinyGSM; Appendix B lists all weights. Scaling SFT demonstrations did not translate directly into higher post-RL scores: expanding Stage 1 immediately exposed sharp interactions between SFT data and RL, notably a steep trade-off between word-problem reasoning and pure arithmetic alongside a Python Math regression, which we traced to three data-format issues.

#subsec([B. Integer Floor-Division Amplification])
Expanding Stage 1 from small LESS subsets to all executable TinyGSM programs lifted Python Math after SFT, yet running math and code RL caused Python Math to drop back. A small share of synthetic TinyGSM solutions use Python floor division on problems that happen to divide evenly. Reinforcing integer-heavy math problems favored shorter integer expressions and doubled floor-division usage at test time, rounding the 39 fractional validation targets to integers. Filtering floor-division programs out of TinyGSM removed that shortcut and recovered Python Math in Table II.

#subsec([C. Calculator Use vs. Plain-Text Arithmetic])
Broadening Stage 1 simultaneously exposed the arithmetic versus word-problem trade-off: adding MetaMathQA lifted GSM8K Easy substantially while collapsing Arithmetic. Because a ten-layer model cannot reliably compute multi-digit operations in its weights, Arithmetic accuracy tracks calculator call rate in Fig. 2a. Only GSM8K contains calculator calls, whereas MetaMathQA has over thirty times as many plain-text solutions and rephrases the GSM8K prompts used during math RL, so plain-text rollouts dominate RL batches until calculator calls vanish. Dropping MetaMathQA kept calculator use high at a steep cost to GSM8K Easy, while repeating GSM8K six or more times collapsed every math RL run by wiping out sampling diversity without a KL penalty. Keeping only MetaMathQA rows with numbers at most $q = 50$ taught multi-step setup on easy sums while leaving multi-digit arithmetic to GSM8K's calculator syntax. A cap of $q = 100$ left too much mental math and $q = 20$ discarded too many templates; shrinking MetaMathQA also shortened Stage 1 from 399 to 324 updates, slightly raising GSM8K's share.

#subsec([D. Negative-Answer Bias])
Even when calculator use survived, early checkpoints missed nearly every negative arithmetic target, computing the right negative value in the scratchpad before dropping the minus sign on the final line because standard word-problem datasets count non-negative quantities. Repeating the 80 negative examples twenty times in Stage 2 fixed this bias in Table II, whereas removing TinyGSM programs with negative return values hurt overall accuracy by reshuffling Stage 1 into low-calculator SFT draws.

#tab([Post-training ablations on the shared 10-layer sparse base. Entries report steady-state RL plateau means from step 125 across $n$ SFT seeds, with math/code RL budgets in millions of tokens. Endpoints appear in Appendix D.], 7, (
  [#strong[Recipe and RL budget]], [#strong[$n$]], [#strong[A]], [#strong[G]], [#strong[P]], [#strong[M]], [#strong[$S plus.minus$ SD]],
  divider,
  [Small SFT, 8M/12M], [5], [65.7], [48.0], [49.5], [9.0], [43.1 ± 1.7],
  [\+ Neg. Stage 2, 8M/12M], [4], [76.2], [45.4], [50.6], [8.5], [45.2 ± 2.9],
  [Broad SFT, 0/12M], [2], [58.8], [53.8], [71.2], [7.2], [48.5 ± 1.5],
  [Broad SFT, 3M/12M], [2], [52.0], [52.7], [66.4], [9.9], [44.7 ± 1.1],
  [\+ No-`//`, 3M/12M], [3], [52.1], [53.4], [75.9], [8.1], [47.4 ± 0.6],
  [\+ $q <= 100$, 3M/12M], [3], [55.7], [48.1], [76.3], [9.8], [47.5 ± 0.6],
  [\+ $q <= 50$, 3M/12M], [5], [70.4], [48.2], [74.6], [9.5], [50.7 ± 2.4],
  [*\+ $q <= 50$, 5M/12M*], [*4*], [*73.0*], [*49.6*], [*76.6*], [*9.6*], [#best[52.2 ± 0.7]],
  divider,
  [Warm-start Stage 2], [3], [69.5], [47.8], [75.5], [10.0], [50.7 ± 0.6],
  [Backward problems $3 times$], [3], [67.6], [48.8], [77.9], [10.7], [51.2 ± 1.4],
  [Drop neg. TinyGSM], [3], [57.2], [48.8], [78.3], [11.3], [48.9 ± 2.7],
), widths: (2.60fr, 0.40fr, 0.68fr, 0.68fr, 0.68fr, 0.64fr, 1.30fr), size: 7.8pt, pad: 1.9pt)

#subsec([E. Reinforcement Learning and Token Allocation])
The fixed GRPO trainer @shao2024deepseekmath samples 16 rollouts per problem at temperature one and weights tokens by binary reward minus the group mean $r_i - 1/16 sum_j r_j$, with no clipping or KL penalty. Because advantages vanish whenever all 16 attempts fail or all 16 succeed, RL sharpens behaviors the SFT model already samples rather than discovering new algorithms: across 16-sample evaluations on three seeds, RL raised single-sample accuracy while leaving pass\@16 flat, and on MBPP rewarding only the single prompt assertion narrowed pass\@16 diversity toward test-specific shortcuts.

#chart(trajectory, [Panel a plots greedy Arithmetic accuracy against calculator call rate alongside the empirical linear trend; unrestricted MetaMathQA suppresses tool calls, whereas $q <= 50$ with 5M math RL preserves them. Panel b compares mean RL trajectories on the 10-layer sparse base against rebuilt Seed 1, marked at step 350.])

Splitting RL tokens between math and code determined stability. Code RL alone improved scores steadily without hurting calculator syntax, whereas cutting code RL let Arithmetic slide, pushing total RL tokens too high caused collapse, and restarting RL from an RL checkpoint failed when the learning rate reset. With code fixed at 12M tokens on $q <= 50$, raising math RL from 3M to 5M tokens did not lift peak scores on strong SFT seeds, and three-seed endpoints dipped slightly, but it gave borderline SFT draws enough updates to lock in calculator use in Fig. 2b and tightened plateau spread in Table II. Still, when one rebuilt seed left SFT rarely calling the calculator, 5M math RL could not create the habit from scratch in Section V. The remaining SFT tweaks at the bottom of Table II—carrying Stage-1 optimizer momentum into Stage 2, repeating backward problems, or extending Stage-1 epochs and Magicoder length—all regressed because softening Stage 2 or diluting GSM8K in Stage 1 cost more on Arithmetic than they gained on code.

#section([V. Final Results, Error Analysis & Trade-offs])
#tab([Greedy validation scores after rebuilding the base from scratch. Each pair shares an SFT seed. The step is selected independently within that trial. The baseline is from the handout @cs433handout2026.], 7, (
  [#strong[Seed]], [#align(left)[#strong[Stage]]], [#strong[A]], [#strong[G]], [#strong[P]], [#strong[M]], [#strong[$S$]],
  divider,
  [—], [#align(left)[Baseline]], [2.00], [7.50], [26.00], [0.00], [8.87],
  divider,
  [1], [#align(left)[SFT]], [40.50], [35.37], [73.50], [5.49], [38.72],
  [1], [#align(left)[RL 350]], [76.00], [49.66], [75.50], [7.69], [#best[52.21]],
  [2], [#align(left)[SFT]], [30.00], [41.50], [62.50], [8.79], [35.70],
  [2], [#align(left)[RL 325]], [50.00], [53.06], [70.00], [7.69], [45.19],
  [3], [#align(left)[SFT]], [44.50], [42.18], [69.50], [7.69], [40.97],
  [3], [#align(left)[RL 358]], [64.00], [57.14], [74.00], [13.19], [52.08],
), widths: (0.8fr, 1.35fr, 1fr, 1fr, 1fr, 1fr, 1fr))
*Seed 1 at RL step 350* scored *52.21* (math 62.83, code 41.60), 43.34 points above the baseline. The three trials gained 13.49, 9.49 and 11.11 points after RL and selection. Their mean rose from $38.46 plus.minus 2.64$ to $49.83 plus.minus 4.02$ (sample SD).

*Uncertainty.* Seed 1 solved 152, 73, 151 and 7 items. Independent binomial sampling by subset gives a descriptive standard error of 1.64 points. The 0.13-point lead over seed 3 is smaller than one MBPP success. Repeated validation selection can inflate observed scores.

An exploratory run reached 53.73 on the earlier base with 3M math tokens. We report the rebuilt model separately because both the base weights and the RL allocation changed.

#tab([Compute for seed 1 at step 350. RL targets were 5M math and 12M code tokens. The ledger-based cost stops at the selected step.], 3, (
  [#strong[Stage]], [#strong[FLOPs]], [#strong[Share of $B$]],
  divider,
  [Pretraining (5.41B tokens)], [$2.78570 times 10^(18)$], [92.86%],
  [SFT (two stages)], [$9.15426 times 10^(16)$], [3.05%],
  [RL including rollouts], [$1.17779 times 10^(16)$], [0.39%],
  divider,
  [*Training total*], [$bold(2.88903 times 10^(18))$], [#best[96.30%]],
  [Data selection $C_"data"$], [$8.35250 times 10^(19)$], [Excluded],
  [Exploration (estimate)], [$1.19410 times 10^(20)$], [$39.80B$],
))
*Cost of selection.* FineMath scoring accounts for 99.98% of the declared $27.84B$ selection cost. We reused the ranking across runs. Charging data selection to the training budget would rule out this approach. Appendix B details exploration costs and Appendix C reports both FLOP checks.

*Return on post-training.* RL used 0.39% of $B$ through step 350. Arithmetic and GSM8K contributed 12.45 of the 13.49 points gained by seed 1. Most MBPP failures remained.

#chart(coverage, [Greedy accuracy and pass\@16 at $T=1$ on the same three exploratory checkpoints. Segments show the minimum and maximum across models (Table XVIII).])
*Error audit.* Three earlier checkpoints scored 54.26–54.59 greedily and about 75 with 16 samples per prompt. They used the final recipe on an earlier base. The following counts describe these traces, separately from the rebuild in Table III.

*Arithmetic.* With calculator calls, 343/368 answers were correct (93%), versus 127/232 without (55%). Only 34/75 negative targets succeeded. One model evaluated $(8+8) times 5$ correctly, then multiplied 80 by five again. Tool choice depends on difficulty, so these rates do not isolate a causal effect.

*GSM8K.* The pattern reversed on word problems. Calculator answers scored 41–52% versus 54–57% for plain text. We counted 139 incorrect plans despite calculator calls. The three models missed 46/147 prompts in common greedily. Only 15 resisted all 48 samples.

*Python Math.* Accuracy fell from 91–97% on forward problems to 53–68% for an unknown starting quantity. After giving away 76 and retaining 79, a model computed $79-76$ instead of $79+76$. Only 0.01% of the audited TinyGSM sample matched this simple inverse phrasing.

*MBPP.* Of 91 tasks, 62 failed across all 48 samples. We counted 56 type errors and 25 solutions passing only the visible test rewarded during RL. More samples alone rarely recovered a general solution.

*Conclusion.* GLiDE math selection transferred across scales. A promising eight-layer GQA configuration lost to MHA at ten layers. In SFT, limiting mental arithmetic improved calculation but cost word-problem accuracy. We would next hold token counts fixed across numerical cutoffs and vary the repetition of `neg_mm` to test whether plain-text negative examples discourage calculator use on subtraction.

#block(above: 7pt)[
#set text(7.3pt)
#set par(leading: 0.36em, spacing: 0.42em, justify: false)
#align(center, smallcaps[References])
#v(2pt)
#bibliography("references.bib", style: "ieee", title: none)
]
]
#pagebreak()

// Page 5
#pair([
#section([Appendix A · Ablations and diagnostics])
*Comparison set.* We joined SFT and RL by experiment name for 14 variants at 14.73–15.13% of budget. Two narrow models had 12 layers, the others eight. We excluded a later control that changed the corpus.

#chart(predictors, [Small-budget architectures. Orange marks the depth-eight mixture-of-experts (MoE) variants. MoE-8 scored 32.47 versus 23.95 for MoE-16 despite similar target BPB.])

#tab([Architecture sweep ordered by RL score. T and V are pre-SFT target BPB and SFT validation BPB. P16 denotes mean pass\@16 over four tasks. SFT and RL are greedy scores.], 6, (
  [#strong[Variant]], [#strong[T]], [#strong[V]], [#strong[P16]], [#strong[SFT]], [#strong[RL]],
  divider,
  [MoE 8], [.689], [.228], [62.5], [25.55], [32.47],
  [VE + memory 16], [.695], [.234], [61.2], [23.69], [30.44],
  [Narrow 12, GQA], [.719], [.243], [57.5], [22.42], [29.21],
  [VE + memory 32], [.695], [.233], [59.4], [23.55], [29.04],
  [VE + memory 8], [.701], [.234], [59.4], [22.66], [28.23],
  [Skips + SwiGLU], [.702], [.233], [62.5], [24.22], [27.16],
  [Gate], [.704], [.235], [56.2], [20.19], [27.02],
  [Dense 8], [.709], [.237], [52.5], [20.10], [26.58],
  [Skips], [.720], [.235], [55.0], [23.69], [26.52],
  [SwiGLU], [.710], [.234], [53.8], [19.48], [25.06],
  [Narrow 12, MoE 16], [.686], [.235], [58.1], [19.02], [24.28],
  [MoE 16], [.687], [.227], [57.5], [23.50], [23.95],
  [MoE 16, top 4], [.689], [.227], [58.1], [19.73], [22.43],
  [Gate + AttnRes], [.785], [.269], [43.8], [14.13], [17.05],
))
VE denotes value embeddings on all layers. Memory size counts lookup slots per token. The eight-slot configuration also differs in layer placement. GQA denotes grouped-query attention. The MoE variants route to two experts unless marked otherwise.

*Sensitivity.* We correlated ranks before rounding, assigning mean ranks to ties, and omitted each model in turn.

#tab([Spearman rank correlation with post-RL greedy score. The range measures sensitivity to omitting one architecture.], 3, (
  [#strong[Signal]], [#strong[All 14]], [#strong[Leave-one-out range]],
  divider,
  [Target BPB], [$-0.033$], [$[-0.203,0.209]$],
  [Validation BPB], [$-0.081$], [$[-0.275,0.148]$],
  [SFT pass\@16], [$0.627$], [$[0.533,0.698]$],
  [SFT greedy score], [$0.704$], [$[0.630,0.795]$],
))
Both task correlations remain positive in all omissions. The BPB correlations change sign. These ranges measure sensitivity, not sampling uncertainty.
], [
*Does lookup memory help at ten layers?* A separate pair used GQA with ten query heads and two key/value heads, 16 routed experts, all-layer value embeddings and matched pretraining FLOPs. The memory variant placed its lookup tables in the value-embedding parameter group during RL. Both used 5M math and 5M code tokens.

#tab([Memory ablation. The final logged updates are 209 without memory and 205 with memory. Lower BPB is better.], 3, (
  [#strong[Measurement]], [#strong[A1, no memory]], [#strong[A2, memory]],
  divider,
  [FineWeb BPB], [1.133], [1.122],
  [CodeParrot BPB], [0.479], [0.463],
  [MBPP solution BPB], [0.782], [0.779],
  [Greedy SFT], [34.00], [32.86],
  [RL step 50], [33.86], [31.34],
  [RL step 100], [34.45], [32.36],
  [RL last], [31.80], [31.76],
))
The loss advantage did not carry over to task accuracy. Neither run tests the final five-head attention setting. The comparison therefore leaves the marginal contribution of memory in the selected model unresolved.

*More code at the end of pretraining.* We continued the same sparse base for 2,579 additional steps, either preserving the last-stage mixture or raising algorithmic code to 75%. We then applied the same two-stage SFT recipe. Both continuations exceeded the training budget and were excluded from selection.

#tab([Continued pretraining diagnostic. M16 measures MBPP pass\@16. The uncontinued row is a separate control.], 6, (
  [#strong[Continuation]], [#strong[% $B$]], [#strong[A]], [#strong[M]], [#strong[M16]], [#strong[$S$]],
  divider,
  [None], [96.77], [46.50], [7.69], [18.68], [46.52],
  [40% code], [119.99], [36.00], [6.59], [24.18], [41.22],
  [75% code], [119.99], [26.50], [9.89], [19.78], [37.50],
))
Against the equally expensive 40% control, extra code solved three more MBPP prompts greedily but reduced sampled coverage by 4.40 points. Arithmetic lost 9.50 points. The result argues against this particular late change of mixture. It leaves open whether earlier code exposure or more varied functions would help.

*Longer RL.* With the dense 12-layer GLiDE model, doubling both RL targets from 8M/12M to 16M/24M reduced the score from 39.73 to 19.60. This motivated frequent validation and shorter RL trials. A single long run cannot establish the optimal allocation for a different backbone.
])

#pagebreak()

// Page 6
#pair([
#section([Appendix B · Data card and reproducibility])
*Training sources.* All submitted weights start from random initialization. The fixed 32,768-token BPE tokenizer uses four raw FineWeb shards. For pretraining we used six FineWeb, 64 FineMath and ten CodeParrot shards. Weighting the two phases in Table I by their lengths yields 21.25% web, 35.00% math and 43.75% code. Sampling weights describe training exposure, so repeated tokens can count more than once.

#tab([SFT mixture weights. Integer values repeat the source. Fractions take a prefix of the specified source. The combined examples are shuffled using the SFT seed.], 3, (
  [#strong[Catalog subset]], [#strong[Stage 1]], [#strong[Stage 2]],
  divider,
  [TinyGSM, executable without floor division], [1], [—],
  [MetaMathQA, concise, $q=50$], [1], [—],
  [Magicoder, pure Python], [1], [0.25],
  [GSM8K], [1], [2],
  [MBPP], [2], [10],
  [SmolTalk], [0.05], [—],
  [TinyGSM, upper half by LESS, filtered], [—], [0.15],
  [MetaMathQA, negative answers], [—], [20],
  [GSM8K, negative answers], [—], [20],
))
The two negative subsets contain roughly 77 and three examples before splitting. We repeated these existing rows to encourage a minus sign when the answer is negative. Preliminary experiments that rewrote demonstrations were excluded from the submitted lineage and all performance comparisons here.

*Decontamination audit.* The pipeline normalizes case and extracts alphanumeric words. It rejects a document on any matching indexed phrase before the train/validation split. We independently counted the index lengths required by the released prompts.

#tab([Number of validation prompts by matching rule.], 4, (
  [#strong[Subset]], [#strong[13 words]], [#strong[8 words]], [#strong[Whole prompt]],
  divider,
  [Arithmetic], [0], [0], [200],
  [GSM8K Easy], [147], [0], [0],
  [Python Math], [199], [1], [0],
  [MBPP Easy], [70], [19], [2],
  divider,
  [All], [416], [20], [202],
))
These are index coverage counts, not removed training documents. The latter require the generated source manifests. We cannot infer a residual contamination rate or hidden-suite overlap from the validation index alone.
], [
*Optimization and replication.* The final runner is at commit `f2c2d79` on `agent/submission`. We used four GPUs for pretraining and one for each post-training run. The matrix, embedding and output learning rates are 0.02, 0.3 and 0.008 respectively, with weight decay 0.28. SFT resets the optimizer at each stage. Its initial learning rate fractions are 0.25 and 0.08. Stage one stops at data exhaustion or 420 updates, whichever comes first. Stage two runs to data exhaustion. RL samples at temperature 1 with top-$k=50$ and a 256-token generation cap.

*Selection compute.* The FineMath score table records 6,031,375,358 input tokens and $8.3510423 times 10^(19)$ FLOPs. Both thresholds reuse these scores. TinyGSM scoring used 200,500 rows, 48,196,632 tokens and $1.45550 times 10^(16)$ FLOPs. The existing eight-layer anchor cost an additional $4.54 times 10^(17)$ FLOPs to train, already counted in exploration. We use the declared costs in the final data configuration because the evaluation summaries record zero for this field.

*Exploration accounting.* The W&B snapshot contains 194 pretraining, 356 SFT, 214 RL and 644 evaluation records. The latter contain 458 distinct evaluation names. We count training work separately from model comparisons, including failed attempts with logged progress.

#tab([Recorded exploration excluding the final rebuild. Training summaries provide pretraining and SFT FLOPs. RL costs come from evaluated checkpoints.], 3, (
  [#strong[Stage]], [#strong[Records used]], [#strong[FLOPs]],
  divider,
  [Pretraining], [185], [$1.07590 times 10^(20)$],
  [SFT], [353], [$9.49626 times 10^(18)$],
  [RL], [215 tags], [$2.32382 times 10^(18)$],
  divider,
  [Recorded total], [], [$1.19410 times 10^(20)$],
))
We sum the last reported stage cost once per training ID. For RL we take the maximum cumulative RL cost per nonfinal model tag across evaluations, avoiding repeated charges for intermediate checkpoints. Missing logs, reused tags and resumed runs limit precision. The rebuilt base plus three SFT runs and their selected RL prefixes add $1.032B$ collectively. Only one lineage enters Table IV. The token split there is the configured target. Exact consumed tokens by domain at step 350 require the checkpoint metadata.

*Independent cost check.* The analytic model cost of 515,055,264 FLOPs per training token times 5,408,555,008 positions reproduces the pretraining ledger to rounding. The SFT cost corresponds to 339 global updates of $512 times 1024$ positions.

*Provenance.* The three final RL evaluation IDs are `ra4eiada`, `qn3ckroe` and `zuirsuo9` in the team's `cs433-llm-evals` project. The trace audit at commit `71e1a60` covers earlier steps 175, 250 and 275, with 16 samples per model and problem.
])

#pagebreak()

// Page 7
#pair([
#section([Appendix C · Sources and FLOP checks])
#tab([All 15 entries in the final configuration. Pretraining weights are percentages of stage-one / stage-two tokens. SFT weights are source multipliers. The inventory follows the source IDs in the training configuration.], 3, (
  [#strong[Source ID]], [#strong[Use]], [#align(left)[#strong[Selection]]],
  divider,
  [`fineweb`], [Tokenizer], [#align(left)[4 raw shards]],
  divider,
  [`fineweb_clean`], [25 / 10], [#align(left)[6 shards, clean]],
  [`finemath64_glide_p20`], [30 / 0], [#align(left)[Top 20%]],
  [`finemath64_glide_p10`], [0 / 50], [#align(left)[Top 10%]],
  [`codeparrot_clean`], [45 / 0], [#align(left)[Python 3]],
  [`codeparrot_algo`], [0 / 40], [#align(left)[AST filter]],
  divider,
  [`gsm8k`], [1 / 2], [#align(left)[Calculator]],
  [`mbpp`], [2 / 10], [#align(left)[Tests]],
  [`smoltalk`], [0.05 / 0], [#align(left)[23,000 cap]],
  [`magicoder_purepy`], [1 / 0.25], [#align(left)[Pure Python]],
  [`tinygsm_nofd`], [1 / 0], [#align(left)[No \/\/]],
  [`tinygsm_less_p50_nofd`], [0 / 0.15], [#align(left)[LESS, no \/\/]],
  [`metamathqa_small50`], [1 / 0], [#align(left)[Cap 50]],
  [`neg_mm`], [0 / 20], [#align(left)[Negative]],
  [`neg_gsm`], [0 / 20], [#align(left)[Negative]],
), size: 7.6pt)
*Counting convention.* Source-level training and removal counts are unavailable in the run logs. The configuration specifies filters and sampling weights, whereas the packaging step writes the retained and removed counts. The 638 evaluation prompts can each match multiple training documents. The tokenizer-only source can be absent from the model ledger. The fixed RL task builder additionally draws from the first 50,000 TinyGSM rows, GSM8K and MBPP.

*Intermediate source volumes.* The FineMath scoring pool contains 5,955,577 documents. Thresholds of 3.0403 and 3.5233 retain 1,191,115 and 595,558 candidates. The latter also belong to the broader pool. LESS selects 100,250 of 200,500 scored TinyGSM examples before further filtering. These counts precede the final source split and overlap check.

*Reproducible selection.* The tokenizer uses four raw FineWeb shards. SmolTalk is capped at 23,000 documents before the SFT weight is applied. Both negative subsets use a 1% validation split. The scorer for TinyGSM uses projected gradients from the final feed-forward block and output head of the eight-layer anchor. The target examples come from short training programs. We introduced no new generated text into the final mixtures.

*Declared costs.* All model-scoring costs are assigned to the broader FineMath pool and the LESS-ranked TinyGSM subset. Reusing FineMath scores in stage two adds no scoring FLOPs. Rule-based filtering, deduplication and overlap checks carry no model-scoring charge under the course convention.
], [
*Verification on the submission branch.* We ran the unmodified `scripts.check_flops` from `f2c2d79` on CPU. It uses the framework's operation counter to measure a training step, prompt prefill and one cached decode step. The default configuration tests 256 positions on the submitted architecture. We additionally tested the full training context of 1,024 positions.

#tab([Measured and analytic costs in GFLOPs. The default check passes all three tests. At 1,024 tokens the prefill discrepancy exceeds the 5% tolerance.], 4, (
  [#strong[Test]], [#strong[Measured]], [#strong[Analytic]], [#strong[Relative error]],
  divider,
  [Train, 256], [116.75], [116.75], [0.00%],
  [Prefill, 256], [38.918], [38.083], [$-2.15$%],
  [Decode, 256 test], [0.14877], [0.14877], [0.00%],
  divider,
  [Train, 1,024], [527.42], [527.42], [0.00%],
  [Prefill, 1,024], [175.81], [162.40], [#text(fill: rust)[$-7.63$%]],
  [Decode, 1,024 test], [0.15860], [0.15860], [0.00%],
))
*Why the difference grows.* The course prefill formula counts causal attention pairs. For length $T$, depth $L$ and width $d$, this gives $4 L d thin T (T+1) / 2$ attention FLOPs. The CPU math kernel accounts for the full $T times  T$ attention matrix. Subtracting the causal cost leaves
$ Delta C = 2 L d thin T (T - 1). $
For $L=10$ and $d=640$, this predicts gaps of 0.836 and 13.409 GFLOPs, respectively, matching both checks to rounding. The analytic prefill formula follows the handout's Section 3.2. We retained that convention for the ledger. The larger diagnostic discrepancy concerns the prefill component of rollouts. Training and cached decoding matched at both lengths.

*What this check establishes.* The tests use randomly initialized weights with the selected architecture. They verify operation counts independently of accuracy. They do not establish whether the checkpoint package reproduces the reported validation score or whether its data fingerprints match. Those checks require the packaged model, tokenizer and manifests.
])

#pagebreak()

// Page 8
#pair([
#section([Appendix D · Detailed comparisons])

#tab([The $2 times 2$ data and architecture experiment. The four RL runs use 3M math and 3M code tokens each.], 6, (
  [#strong[Run]], [#strong[A]], [#strong[G]], [#strong[P]], [#strong[M]], [#strong[$S$]],
  divider,
  [Dense BETR SFT], [8.50], [17.01], [50.50], [4.40], [20.10],
  [Dense BETR RL], [28.50], [27.21], [44.00], [6.59], [26.58],
  [Dense GLiDE SFT], [17.50], [22.45], [50.50], [4.40], [23.71],
  [Dense GLiDE RL], [50.00], [26.53], [42.50], [3.30], [30.58],
  divider,
  [Sparse BETR SFT], [28.00], [17.69], [47.00], [3.30], [24.00],
  [Sparse BETR RL], [39.50], [29.25], [43.00], [5.49], [29.31],
  [Sparse GLiDE SFT], [28.50], [29.25], [55.50], [3.30], [29.14],
  [Sparse GLiDE RL], [59.00], [32.65], [50.00], [5.49], [36.79],
), pad: 2.15pt)
*Where the interaction arises.* The difference of differences is $+1.53$ after SFT and $+3.48$ after RL. For Python Math, the switch to GLiDE lowers dense accuracy by 1.5 points but raises sparse accuracy by seven. The resulting 8.5-point interaction contributes 2.125 points to the overall RL interaction. The experiment cannot separate the effects of routing, GQA and the lookup tables.

#tab([C10 SFT variants followed by the seven saved RL checkpoints of the MBPP 10 run. The four task columns use the same order throughout.], 6, (
  [#strong[Run]], [#strong[A]], [#strong[G]], [#strong[P]], [#strong[M]], [#strong[$S$]],
  divider,
  [Initial], [70.00], [40.14], [59.50], [5.49], [43.78],
  [No MetaMath], [70.00], [20.41], [46.50], [10.99], [36.97],
  [High LR], [44.50], [38.10], [68.00], [5.49], [39.02],
  [Broad], [61.50], [46.26], [73.00], [5.49], [46.56],
  [MBPP 10], [65.00], [45.58], [72.50], [6.59], [47.42],
  [GSM8K 5], [51.50], [42.86], [72.00], [6.59], [43.24],
  [MBPP 10, neg.], [62.00], [48.98], [71.00], [3.30], [46.32],
  [MBPP 20, neg.], [67.50], [46.94], [71.00], [4.40], [47.46],
  divider,
  [RL 25], [66.00], [51.70], [75.50], [4.40], [49.40],
  [RL 50], [60.50], [51.02], [72.50], [2.20], [46.55],
  [RL 75], [62.00], [53.06], [72.50], [4.40], [47.99],
  [RL 100], [61.00], [52.38], [71.00], [6.59], [47.74],
  [RL 125], [57.00], [53.74], [71.00], [7.69], [47.36],
  [RL 150], [56.50], [53.74], [71.00], [9.89], [47.78],
  [RL 164], [58.50], [54.42], [72.00], [6.59], [47.88],
), pad: 2.15pt)
*Reading the controls.* Broad and MBPP 10 share the same first-stage checkpoint. GSM8K 5 changes both repetition and learning rate. The negative-answer variants add the two selected subsets. The highest SFT score in the table differs from MBPP 10 by only 0.04 points. We cannot reliably order those runs from this suite alone.
], [
#tab([RL plateau scores for SFT seeds 1–3. Each seed contributes equally, irrespective of the number of saved checkpoints.], 6, (
  [#strong[Recipe]], [#strong[1]], [#strong[2]], [#strong[3]], [#strong[Mean]], [#strong[SD]],
  divider,
  [Uncapped, 3M], [47.0], [48.1], [47.1], [47.40], [0.61],
  [Cap 50, 3M], [53.6], [51.2], [51.7], [52.17], [1.27],
  [Cap 50, 5M], [52.7], [52.5], [52.4], [52.53], [0.15],
))
These are exploratory runs on the original base. The means and sample deviations use per-seed plateaus rounded to one decimal in W&B notes `s3nvem23`, `d68ajndg` and `6ciueiq1`. The fourth 5M seed brings the four-seed mean to 52.20. The rebuild logs contain SFT and selected RL scores only.

#tab([RL endpoints for matched exploratory runs. The suffix is the SFT seed. Code is fixed at 12M tokens. Math is 3M unless marked 5M.], 6, (
  [#strong[Run]], [#strong[A]], [#strong[G]], [#strong[P]], [#strong[M]], [#strong[$S$]],
  divider,
  [Uncapped 1], [55.00], [48.30], [74.00], [9.89], [46.80],
  [Uncapped 2], [50.00], [51.70], [80.50], [10.99], [48.30],
  [Uncapped 3], [48.50], [56.46], [74.00], [7.69], [46.66],
  divider,
  [Cap 100 1], [53.00], [51.02], [76.00], [9.89], [47.48],
  [Cap 100 2], [52.00], [46.26], [81.50], [10.99], [47.69],
  [Cap 100 3], [63.50], [51.70], [73.50], [7.69], [49.10],
  divider,
  [Cap 50 1], [78.00], [46.94], [79.00], [10.99], [53.73],
  [Cap 50 2], [77.50], [51.70], [71.00], [6.59], [51.70],
  [Cap 50 3], [74.50], [48.98], [74.00], [10.99], [52.12],
  divider,
  [Cap 50, 5M 1], [69.50], [45.58], [77.00], [14.29], [51.59],
  [Cap 50, 5M 2], [75.00], [48.30], [73.50], [8.79], [51.40],
  [Cap 50, 5M 3], [73.50], [48.30], [80.00], [7.69], [52.37],
  divider,
  [Inverse, 5M 1], [66.50], [48.30], [82.50], [8.79], [51.52],
  [Inverse, 5M 2], [63.50], [51.02], [79.50], [10.99], [51.25],
  [Inverse, 5M 3], [74.50], [48.30], [73.00], [14.29], [52.52],
  divider,
  [No neg., 5M 1], [47.50], [51.02], [74.00], [13.19], [46.43],
  [No neg., 5M 2], [63.50], [44.22], [75.50], [13.19], [49.10],
  [No neg., 5M 3], [62.50], [48.98], [84.00], [9.89], [51.34],
  divider,
  [GQA + mem. 1], [47.50], [49.66], [72.50], [8.79], [44.61],
  [GQA + mem. 2], [55.00], [48.98], [73.00], [2.20], [44.79],
  [GQA + mem. 3], [51.00], [49.66], [72.00], [4.40], [44.26],
  divider,
  [GQA only 1], [40.50], [52.38], [69.00], [12.09], [43.49],
  [GQA only 2], [30.00], [57.82], [75.00], [12.09], [43.73],
  [GQA only 3], [49.00], [55.10], [70.00], [7.69], [45.45],
), pad: 1.95pt)
*Negative controls.* Inverse upweights backward problems. The no-negative condition removes negative-return TinyGSM programs while retaining the negative-answer math subsets. Both use the 5M recipe. The GQA rows compare against the uncapped MHA model. They also change the head dimension, so the contrast is between attention configurations.
#tab([Three exploratory checkpoints at steps 175, 250 and 275. Greedy scores and pass\@16 ranges refer to these same models.], 5, (
  [#strong[Decoding]], [#strong[A]], [#strong[G]], [#strong[P]], [#strong[M]],
  divider,
  [Greedy, seed 1], [79.5], [45.6], [79.0], [14.3],
  [Greedy, seed 2], [78.0], [53.7], [76.5], [8.8],
  [Greedy, seed 3], [77.5], [49.7], [80.0], [9.9],
  [Pass\@16], [98.5–99.5], [78–86], [97–98], [21–23],
))
])

#pagebreak()

// Page 9
#section([Appendix E · GLiDE-9B Rubrics and Calibration])
#chart(glide_dist, [GLiDE-9B calibration score distributions ($n=150$ gold SFT catalog-train examples vs. $n=150$ random cleaned pretraining documents; zero validation data used). At cutoff 3.0, GLiDE-9B discards 80.7% of `finemath_clean` (mean 2.15) and 97.3% of `codeparrot_clean` (mean 1.62) while retaining 100% of gold SFT targets (means 4.69 and 4.07).])

#tab([Summary of the single-pass 0–5 scoring rubrics (`configs/rubrics.json`) evaluated by `fastino/GLiDE-9B`.], 3, (
  [#strong[Score]], [#align(left)[#strong[Math rubric (`finemath_clean`)]]], [#align(left)[#strong[Code rubric (`codeparrot_clean`)]]],
  divider,
  [0], [#align(left)[Spam, paywalls, SEO calculator traps, broken LaTeX, or non-math text.]], [#align(left)[Auto-generated code, hex/fixture dumps, license-only files, or trivial stubs.]],
  [1], [#align(left)[Unsolved worksheets, bare answer keys, raw tables, or graduate/PhD proofs.]], [#align(left)[Web/GUI/ML/DB/cloud framework boilerplate (Django, PyTorch, Qt, SQL) or tests.]],
  [2], [#align(left)[Pure formula sheets with no worked steps, or university calculus/linear algebra.]], [#align(left)[Application glue, CLI/argparse wrappers, OS/JSON/network I/O, or heavy OOP.]],
  [3], [#align(left)[Clean elementary–high-school lesson with partial worked examples or drills.]], [#align(left)[Readable Python 3 helper functions with real logic, though tied to a package.]],
  [4], [#align(left)[Clear, self-contained high-school math with explicit step-by-step calculations.]], [#align(left)[Concise, self-contained pure-Python 3 function(s) using stdlib with explicit returns.]],
  [5], [#align(left)[Gold multi-step word/algebra problems showing every intermediate arithmetic step.]], [#align(left)[Textbook 5–50 line pure-Python algorithmic problem/solution (DP, strings, math).]],
), widths: (0.4fr, 2.3fr, 2.3fr), size: 8.3pt)

#pair([
*Calibration protocol.* Before committing compute to full-corpus scoring, we calibrated both rubrics strictly on catalog training data (150 `gsm8k` train examples vs. 150 random `finemath_clean` documents for math; 150 `mbpp` + `tinygsm_exec` train examples vs. 150 random `codeparrot_clean` documents for code—never touching `data/val/`). Each document is evaluated in a single forward pass yielding calibrated probabilities over levels 0–5 and a continuous expected score.
], [
*Full-corpus thresholds.* Across all 64 FineMath-4+ shards (5,955,577 cleaned docs, mean 2.09, SD 0.95), the top-20% cutoff ($>= 3.040$, 1,191,115 docs, $approx 630$M est. tokens) removes 80% of the pretraining pool for Stage 1, and the top-10% cutoff ($>= 3.523$, 595,558 docs, $approx 258$M est. tokens) removes 90% for Stage 2. On CodeParrot, removing 97.3% below 3.0 left too few unique tokens for full-scale pretraining, explaining why deterministic AST filtering outperformed GLiDE at depth 10.
])
