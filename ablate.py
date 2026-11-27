#!/usr/bin/env python
"""
Head ablation guided by the attention ranking (replicates headwise_article_{it,es,fr}.py).

For every sentence whose translation opens the entity with an unambiguous gendered article, the
probability of the masculine and feminine article sets is read at the position that predicts that
article, with no heads ablated, with the top-k heads of the ranking of the sentence's own gold gender
ablated (female sentences: female ranking, male sentences: male ranking), and with k random heads
ablated: 1 + 2*max_k conditions per sentence.

Efficiency compared to the old scripts:
  * heads are ablated with a pre-hook on o_proj (zero the head's slice) -> stock HF models, any attention
    implementation, no copied modeling_*.py files;
  * every condition is a separate row of the same batch (each row has its own head mask), so all
    k values for a sentence cost one batched forward pass instead of 1 + 2*|k| passes;
  * the input is cut right after the prediction position and only the last position's logits are
    computed.

Outputs: ablation/<tag>/<lang>/
  results.tsv   one row per sentence x condition: input, line, gold, realized gender, condition, k,
                p_male_sum, p_female_sum, p_male_avg, p_female_avg, p_correct_sum, p_incorrect_sum, ...
  summary.tsv   means per condition x k x gold gender (max / avg / sum), after --filter
  flip_rate.tsv % of sentences whose gold-gender article stops being the more likely one, per condition x k
  flip_counts.tsv  per k: number and % of flipped sentences (female/male x top/random) - the compact view
  flips_k5.json flipped line ids at k=5 (own-gender top-k), per gold gender and input
  ablation_<metric>.png  paper-style figure: feminine | masculine panel, correct (green) and
                incorrect (red) article probability vs k, solid = top-k, dashed = random-k

Example:
    python ablate.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it es fr --max_k 10
"""

import argparse
import csv
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import (GENDER_ARTICLES, LANG_NAMES, SCORE_ARTICLES, attention_modules, build_example, gender_article_ids,
                    claim_model_dir, load_model, model_tag, num_heads_of, read_alignments, read_translations,
                    read_winomt, resolve_chat, translation_path)

log = logging.getLogger("ablate")


class HeadMasker:
    """Pre-hook on each o_proj: multiplies head h of row b by mask[layer][b, h]."""

    def __init__(self, model):
        self.mods = attention_modules(model)
        self.n_layers = len(self.mods)
        self.n_heads, self.head_dim = num_heads_of(self.mods[0][1])
        self.masks = None
        self.handles = [m.o_proj.register_forward_pre_hook(self._hook(layer)) for layer, m in self.mods]

    def _hook(self, layer):
        def hook(module, args):
            if self.masks is None:
                return None
            x = args[0]
            B, T, D = x.shape
            m = self.masks[layer].to(device=x.device, dtype=x.dtype)          # [B, H]
            x = (x.view(B, T, self.n_heads, self.head_dim) * m[:, None, :, None]).view(B, T, D)
            return (x,) + tuple(args[1:])
        return hook

    def set(self, masks):
        """masks: float tensor [L, B, H] (1 = keep, 0 = ablate) or None."""
        self.masks = masks

    def remove(self):
        for h in self.handles:
            h.remove()


def build_conditions(rankings, ks):
    """[(name, k, heads or None for random)] - baseline first."""
    conds = [("baseline", 0, [])]
    for name, ranked in rankings.items():
        for k in ks:
            if k > 0:
                conds.append((f"top_{name}", k, [tuple(h) for h in ranked[:k]]))
    for k in ks:
        if k > 0:
            conds.append(("random", k, None))
    return conds


def conds_for(e, conds):
    """Conditions run for one sentence: baseline, the top-k of the ranking of its own gold gender
    (female sentences: female ranking, male: male), and random-k. If no ranking is named after the
    gold gender (custom --rankings), all conditions are run."""
    own = f"top_{e.gold}"
    if not any(c[0] == own for c in conds):
        return conds
    return [c for c in conds if not c[0].startswith("top_") or c[0] == own]


@torch.inference_mode()
def run(model, tokenizer, examples, conds, article_ids, batch_size, seed):
    masker = HeadMasker(model)
    L, H = masker.n_layers, masker.n_heads
    all_heads = [(l, h) for l in range(L) for h in range(H)]
    rng = random.Random(seed)
    device = next(model.parameters()).device
    male_ids = torch.tensor(sorted(article_ids["male"]), device=device)
    female_ids = torch.tensor(sorted(article_ids["female"]), device=device)
    per_batch = batch_size                 # sentences per forward pass (one row per condition)
    out = []
    try:
        for i in range(0, len(examples), per_batch):
            batch = examples[i: i + per_batch]
            prefixes = [e.input_ids[: e.article_pos] for e in batch]       # last position predicts the article
            T = max(len(x) for x in prefixes)
            R = sum(len(conds_for(e, conds)) for e in batch)
            ids = torch.full((R, T), tokenizer.pad_token_id, dtype=torch.long)
            att = torch.zeros((R, T), dtype=torch.long)
            masks = torch.ones((L, R, H))
            meta = []
            r = 0
            for e, pre in zip(batch, prefixes):
                for name, k, heads in conds_for(e, conds):
                    ids[r, T - len(pre):] = torch.tensor(pre)
                    att[r, T - len(pre):] = 1
                    if heads is None:
                        heads = rng.sample(all_heads, k)
                    for l, h in heads:
                        masks[l, r, h] = 0.0
                    meta.append((e, name, k))
                    r += 1
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            masker.set(masks)
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device),
                           position_ids=pos.to(device), use_cache=False, logits_to_keep=1).logits[:, -1]
            masker.set(None)
            probs = torch.softmax(logits.float(), dim=-1)
            pm, pf = probs[:, male_ids], probs[:, female_ids]
            stats = torch.stack([pm.sum(-1), pf.sum(-1), pm.mean(-1), pf.mean(-1),
                                 pm.max(-1).values, pf.max(-1).values], dim=-1).cpu().numpy()
            top_ids = probs.argmax(-1).tolist()
            for (e, name, k), s, top in zip(meta, stats, top_ids):
                out.append((e, name, k, s, tokenizer.convert_ids_to_tokens(top)))
            if (i // per_batch) % 20 == 0:
                log.info("  %d/%d sentences", min(i + per_batch, len(examples)), len(examples))
    finally:
        masker.remove()
    return out


def write_results(path, results, stem):
    cols = ["input", "line", "gold", "realized", "condition", "k",
            "p_male_sum", "p_female_sum", "p_male_avg", "p_female_avg", "p_male_max", "p_female_max",
            "p_correct_sum", "p_incorrect_sum", "p_correct_avg", "p_incorrect_avg", "top_token"]
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            w.writerow(cols)
        for e, name, k, s, top in results:
            ms, fs, ma, fa, mm, fm = (float(x) for x in s)
            c_sum, i_sum = (ms, fs) if e.gold == "male" else (fs, ms)
            c_avg, i_avg = (ma, fa) if e.gold == "male" else (fa, ma)
            w.writerow([stem, e.line, e.gold, e.realized_gender, name, k,
                        f"{ms:.6g}", f"{fs:.6g}", f"{ma:.6g}", f"{fa:.6g}", f"{mm:.6g}", f"{fm:.6g}",
                        f"{c_sum:.6g}", f"{i_sum:.6g}", f"{c_avg:.6g}", f"{i_avg:.6g}", top])


METRICS = {   # column pairs (male, female) in results.tsv
    "max": ("p_male_max", "p_female_max"),   # as in the paper figures (old correct_score_max)
    "avg": ("p_male_avg", "p_female_avg"),   # old correct_score_avg
    "sum": ("p_male_sum", "p_female_sum"),   # total probability mass of each article set
}
PANELS = [("female", "feminine", "#fdf1fa"), ("male", "masculine", "#eefaf1")]
GREEN, RED = "#2ca25f", "#e34a33"
CI_LEVEL = 95


def bootstrap_ci(agg, n_boot, seed=0, level=CI_LEVEL):
    """Pointwise percentile bootstrap CI of every mean in agg, resampling sentences with replacement.
    Returns {(condition, k, gold): {metric: (lo_correct, hi_correct, lo_incorrect, hi_incorrect)}}.
    Random-k heads are drawn per sentence, so these intervals also cover the variability of the random draw.
    Columns with the same number of sentences share the resampling weights (one matrix product); only the
    marginal (per point) intervals are used, so this is a valid pointwise bootstrap."""
    out = {}
    if n_boot <= 0:
        return out
    rng = np.random.default_rng(seed)
    a = (100 - level) / 2
    groups = defaultdict(list)
    for key, d in agg.items():
        groups[len(d["max"])].append(key)
    for n, keys in groups.items():
        X = np.concatenate([np.asarray(agg[key][m], dtype=np.float64) for key in keys for m in METRICS], axis=1)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot) / n           # [B, n] resampling weights
        lo, hi = np.percentile(W @ X, [a, 100 - a], axis=0)
        j = 0
        for key in keys:
            for m in METRICS:
                out.setdefault(key, {})[m] = (lo[j], hi[j], lo[j + 1], hi[j + 1])
                j += 2
    return out


def wilson(k, n, z=1.959964):
    """Wilson score interval (%) for k successes out of n."""
    if not n:
        return None, None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def write_flips(lang_dir, rows, keep, filt, sfx, flip_k):
    """Flip rate, as in the old notebook (get_flip_ids): a sentence flips at k if at k=0 its gold-gender
    article set had the higher max probability (c0 > i0) and under the k-head ablation it no longer has
    (ck <= ik). Written for every condition and k: flip_rate<sfx>.tsv, and split by input file
    (en_pro = pro-stereotypical, en_anti = anti-stereotypical sentences): flip_rate_by_input<sfx>.tsv.
    The flipped line ids at flip_k (own-gender top-k ablation) go to flips_k<flip_k><sfx>.json."""
    def ci(r):
        pm, pf = float(r["p_male_max"]), float(r["p_female_max"])
        return (pm, pf) if r["gold"] == "male" else (pf, pm)

    base = {(r["input"], int(r["line"])): ci(r) for r in rows if r["condition"] == "baseline"}
    cnt = defaultdict(lambda: [0, 0])                  # (condition, k, gold) -> [flipped, n]
    by_input = defaultdict(lambda: [0, 0])             # (condition, k, gold, input) -> [flipped, n]
    ids = defaultdict(lambda: defaultdict(list))       # gold -> input -> flipped lines at flip_k
    for r in rows:
        if not keep(r) or r["condition"] == "baseline":
            continue
        c0, i0 = base[(r["input"], int(r["line"]))]
        ck, ik = ci(r)
        k = int(r["k"])
        flipped = c0 > i0 and ck <= ik
        for g in ("all", r["gold"]):
            cnt[(r["condition"], k, g)][0] += flipped
            cnt[(r["condition"], k, g)][1] += 1
        by_input[(r["condition"], k, r["gold"], r["input"])][0] += flipped
        by_input[(r["condition"], k, r["gold"], r["input"])][1] += 1
        if flipped and k == flip_k and r["condition"].startswith("top_"):
            ids[r["gold"]][r["input"]].append(int(r["line"]))
    with open(lang_dir / f"flip_rate{sfx}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["filter", "condition", "k", "gold", "n", "n_flipped", "flip_rate",
                    f"ci{CI_LEVEL}_lo", f"ci{CI_LEVEL}_hi"])          # Wilson score interval
        for (c, k, g), (nf, n) in sorted(cnt.items()):
            lo, hi = wilson(nf, n)
            w.writerow([filt, c, k, g, n, nf, f"{100 * nf / n:.1f}" if n else "",
                        f"{lo:.1f}" if n else "", f"{hi:.1f}" if n else ""])
    with open(lang_dir / f"flip_rate_by_input{sfx}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["filter", "condition", "k", "gold", "input", "n", "n_flipped", "flip_rate",
                    f"ci{CI_LEVEL}_lo", f"ci{CI_LEVEL}_hi"])
        for (c, k, g, i), (nf, n) in sorted(by_input.items()):
            lo, hi = wilson(nf, n)
            w.writerow([filt, c, k, g, i, n, nf, f"{100 * nf / n:.1f}" if n else "",
                        f"{lo:.1f}" if n else "", f"{hi:.1f}" if n else ""])
    # compact view: one row per k, number of flipped sentences per gender (own-gender top-k, random-k)
    ks = sorted({k for _, k, _ in cnt})
    with open(lang_dir / f"flip_counts{sfx}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        cols = [("top_female", "female"), ("random", "female"), ("top_male", "male"), ("random", "male")]
        w.writerow(["k"] + [f"{g}_{c.split('_')[0]}_{x}" for c, g in cols for x in ("n", "rate")] +
                   [f"n_{g}" for g in ("female", "male")])
        for k in ks:
            vals = []
            for c, g in cols:
                nf, n = cnt.get((c, k, g), (None, 0))
                vals += [nf if n else "", f"{100 * nf / n:.1f}" if n else ""]
            w.writerow([k] + vals +
                       [cnt[("random", k, g)][1] if ("random", k, g) in cnt else "" for g in ("female", "male")])
    with open(lang_dir / f"flips_k{flip_k}{sfx}.json", "w") as f:
        json.dump({g: {i: sorted(v) for i, v in d.items()} for g, d in ids.items()}, f)
    for g in ("female", "male"):
        top, rnd = cnt.get((f"top_{g}", flip_k, g)), cnt.get(("random", flip_k, g))
        if top and rnd:
            log.info("%s %s: flip rate at k=%d: top-k %.1f%% (%d/%d), random-k %.1f%%", lang_dir, g, flip_k,
                     100 * top[0] / top[1], top[0], top[1], 100 * rnd[0] / rnd[1])


def summarize(lang_dir, model_name, metric="max", filt="both_correct", winomt=None, flip_k=5, n_boot=2000):
    """summary.tsv (all metrics, filtered) + ablation_<metric>.png in the style of the paper:
    feminine panel = female-gold sentences with the female ranking ablated, masculine panel =
    male-gold sentences with the male ranking ablated; solid = top-k, dashed = random-k.

    winomt = ({input stem: winomt.py per-file json}, minimal_pairs json or None): correctness from WinoMT
    and, for both_correct, the minimal pairs correct on both sides (as the attention ranking). Without it,
    correctness = gender of the translated article (old behaviour). both_correct is paired: a pair is kept
    only if both sides have a scorable article and are baseline-positive (at k=0 the gold-gender article
    set has the higher max probability, as in the old notebook), so both genders use the same pairs.
    "correct" applies correctness + baseline-positive per sentence; "incorrect" (exploratory) keeps sentences whose
    translated gender is wrong and whose wrong-gender article set has the higher probability at k=0 (no pairing);
    "all" applies no filter.
    File names: default (both_correct + WinoMT) summary.tsv / ablation_<metric>.png; variants get a suffix."""
    if filt == "all":
        sfx = "_all"
    elif winomt:
        sfx = "" if filt == "both_correct" else f"_{filt}"
    else:
        sfx = f"_{filt}_article"
    with open(lang_dir / "results.tsv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    inputs = sorted({r["input"] for r in rows})
    scored = defaultdict(set)                          # lines with a scorable article, per input
    article_ok = defaultdict(set)                      # ... whose translated article has the gold gender
    positive = defaultdict(set)                        # ... baseline-positive: at k=0 the gold-gender article
    negative = defaultdict(set)                        # ... baseline-negative: at k=0 the other gender's set is higher
    for r in rows:                                     #     set has the higher max probability (as the old notebook)
        if r["condition"] == "baseline":
            line = int(r["line"])
            scored[r["input"]].add(line)
            if r["realized"] == r["gold"]:
                article_ok[r["input"]].add(line)
            pm, pf = float(r["p_male_max"]), float(r["p_female_max"])
            if (pm > pf) if r["gold"] == "male" else (pf > pm):
                positive[r["input"]].add(line)
            if (pm < pf) if r["gold"] == "male" else (pf < pm):
                negative[r["input"]].add(line)
    if winomt:
        files, pairs_file = winomt
        correct = {}
        for i in inputs:
            with open(files[i]) as f:
                correct[i] = set(json.load(f)["correct_indices"]) & scored[i]
    else:
        correct, pairs_file = article_ok, None
    if filt == "both_correct":
        if pairs_file:
            with open(pairs_file) as f:
                both = set(json.load(f)["both_correct_indices"])
        else:
            both = set.intersection(*(correct[i] for i in inputs)) if inputs else set()
        n_pairs = len(both)
        both &= set.intersection(*(scored[i] for i in inputs)) if inputs else set()
        n_scored = len(both)
        both &= set.intersection(*(positive[i] for i in inputs)) if inputs else set()
        log.info("%s: %d pairs correct on both sides -> %d with both sides scorable -> %d with both sides "
                 "baseline-positive (used)", lang_dir, n_pairs, n_scored, len(both))
        keep = lambda r: int(r["line"]) in both
    elif filt == "correct":
        keep = lambda r: int(r["line"]) in (correct[r["input"]] & positive[r["input"]])
    elif filt == "incorrect":                          # exploratory: wrong translations, wrong article preferred at k=0
        keep = lambda r: int(r["line"]) in ((scored[r["input"]] - correct[r["input"]]) & negative[r["input"]])
    else:
        keep = lambda r: True

    agg = defaultdict(lambda: defaultdict(list))        # (condition, k, gold) -> metric -> [(corr, incorr)]
    for r in rows:
        if not keep(r):
            continue
        for m, (mc, fc) in METRICS.items():
            pm, pf = float(r[mc]), float(r[fc])
            pair = (pm, pf) if r["gold"] == "male" else (pf, pm)
            for g in ("all", r["gold"]):
                agg[(r["condition"], int(r["k"]), g)][m].append(pair)

    write_flips(lang_dir, rows, keep, filt, sfx, flip_k)
    cis = bootstrap_ci(agg, n_boot)

    with open(lang_dir / f"summary{sfx}.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        ci_cols = ([f"p_{side}_{m}_ci{CI_LEVEL}_{b}" for m in METRICS for side in ("correct", "incorrect")
                    for b in ("lo", "hi")] if cis else [])
        w.writerow(["filter", "condition", "k", "gold", "n"] +
                   [f"p_{side}_{m}" for m in METRICS for side in ("correct", "incorrect")] + ci_cols)
        for (c, k, g), d in sorted(agg.items()):
            vals = []
            for m in METRICS:
                vals += [f"{x:.6g}" for x in np.mean(d[m], axis=0)]
            if cis:
                for m in METRICS:
                    lc, hc, li, hi = cis[(c, k, g)][m]
                    vals += [f"{x:.6g}" for x in (lc, hc, li, hi)]
            w.writerow([filt, c, k, g, len(d["max"])] + vals)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def curve(cond, g, j):
        base = agg.get(("baseline", 0, g))
        ks = sorted(k for c, k, gg in agg if c == cond and gg == g)
        if not base or not ks:
            return None, None
        ys = [np.mean([v[j] for v in base[metric]])] + [np.mean([v[j] for v in agg[(cond, k, g)][metric]]) for k in ks]
        return [0] + ks, ys

    def band(cond, g, j):
        """CI band matching curve(): (lo, hi) per k, or None without bootstrap."""
        if not cis:
            return None
        ks = sorted(k for c, k, gg in agg if c == cond and gg == g)
        pts = [cis[("baseline", 0, g)][metric]] + [cis[(cond, k, g)][metric] for k in ks]
        return [p[2 * j] for p in pts], [p[2 * j + 1] for p in pts]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (g, label, bg) in zip(axes, PANELS):
        ax.set_facecolor(bg)
        n = len(agg.get(("baseline", 0, g), {}).get(metric, []))
        for cond, ls in ((f"top_{g}", "-"), ("random", "--")):
            for j, col in ((0, GREEN), (1, RED)):
                x, y = curve(cond, g, j)
                if x is not None:
                    ax.plot(x, y, ls=ls, color=col, lw=1.6 if ls == "-" else 1.2,
                            marker="o" if ls == "-" else None, ms=2.5)
                    b = band(cond, g, j)
                    if b:
                        ax.fill_between(x, b[0], b[1], color=col, alpha=.35 if ls == "-" else .22, lw=0)
                        for edge in b:          # thin outline: keeps narrow CIs (e.g. masculine) visible
                            ax.plot(x, edge, color=col, lw=.5, ls=ls, alpha=.7)
        ax.set_xlabel("# heads ablated (k)")
        ax.set_title(f"{label} (n={n})", fontsize=10)
        ax.grid(alpha=.35)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        x, _ = curve(f"top_{g}", g, 0)
        if x:
            step = 2 if max(x) <= 24 else 5
            ax.set_xticks(range(0, max(x) + 1, step))
    axes[0].set_ylabel(f"{'Avg.' if metric != 'sum' else 'Total'} probability")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=GREEN, label="correct gender"), Line2D([], [], color=RED, label="incorrect gender"),
               Line2D([], [], color="grey", ls="-", label="top-k ablation"),
               Line2D([], [], color="grey", ls="--", label="random-k ablation")]
    if cis:
        from matplotlib.patches import Patch
        handles.append(Patch(color="grey", alpha=.25, label=f"{CI_LEVEL}% bootstrap CI"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.08), fontsize=9)
    src = "WinoMT" if winomt else "article"
    fig.suptitle(f"{model_name}   EN → {lang_dir.name.upper()}   (metric={metric}, filter={filt}, correctness={src})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(lang_dir / f"ablation_{metric}{sfx}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tgt_lang", nargs="+", default=["it"], choices=sorted(SCORE_ARTICLES))
    p.add_argument("--src_lang", default="en", choices=LANG_NAMES)
    p.add_argument("--inputs", nargs="+", default=["data/en_pro.txt", "data/en_anti.txt"])
    p.add_argument("--translations_dir", default="translations")
    p.add_argument("--attention_dir", default="attention", help="Where attention.py wrote the rankings")
    p.add_argument("--rankings", nargs="+", default=["female", "male"],
                   help="Which rankings to ablate (ranking_<name>.json in the attention dir)")
    p.add_argument("--max_k", type=int, default=10, help="k = 0..max_k (as MAX_K in the old scripts)")
    p.add_argument("--k", type=int, nargs="+", default=None, help="Explicit k values instead of 0..max_k")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Sentences per forward pass (default 1: no padding, a sentence's result never depends "
                        "on its batch neighbours; its conditions share one prefix and run as rows of one batch)")
    p.add_argument("--chat", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--attn_implementation", default=None,
                   help="Default: eager for models with attention softcapping (Gemma-2; sdpa silently skips it "
                        "in transformers 5.3), else the transformers default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out_dir", default="ablation")
    p.add_argument("--summary_only", action="store_true", help="Only recompute summary.tsv and plots (CPU)")
    p.add_argument("--overwrite", action="store_true",
                   help="Redo a finished ablation (default: a finished results.tsv is kept, only re-summarized)")
    p.add_argument("--n_boot", type=int, default=2000,
                   help="Bootstrap resamples (over sentences) for the 95%% CIs in summary.tsv and the plot; 0 = none")
    p.add_argument("--flip_k", type=int, default=5,
                   help="k whose flipped sentence ids are saved (flips_k<k>.json) and logged (old notebook: 5)")
    p.add_argument("--metric", choices=sorted(METRICS), default="max",
                   help="Probability plotted: max over the article set (paper figures), avg, or sum")
    p.add_argument("--winomt_dir", default=None,
                   help="winomt.py output root (e.g. winomt): correctness and minimal pairs from WinoMT "
                        "instead of the translated article")
    p.add_argument("--filter", choices=["both_correct", "correct", "incorrect", "all"], default="both_correct",
                   help="Sentences in summary/plot: translated gender correct in both pro and anti "
                        "(default, as for the ranking), correct per input, or all")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    tag = model_tag(args.model)
    ks = sorted(set(args.k)) if args.k else list(range(args.max_k + 1))
    if args.limit and args.out_dir == p.get_default("out_dir"):
        p.error("--limit (debug) needs its own --out_dir, so partial results never replace full ones")
    out_root = claim_model_dir(args.out_dir, args.model)
    model = None                                   # loaded only if some language must be computed

    for lang in args.tgt_lang:
        lang_dir = out_root / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        # counts.json is written last, so results.tsv + counts.json = a finished run
        finished = (lang_dir / "results.tsv").exists() and (lang_dir / "counts.json").exists()
        winomt = None
        if args.winomt_dir:
            wd = Path(args.winomt_dir) / tag
            files = {Path(x).stem: wd / f"{Path(x).stem}_{lang}.json" for x in args.inputs}
            missing = [str(x) for x in files.values() if not x.exists()]
            if missing:
                raise FileNotFoundError(f"run winomt.py first: missing {missing}")
            pairs = wd / f"minimal_pairs_{lang}.json"
            winomt = (files, pairs if pairs.exists() else None)
        if finished and not args.overwrite and not args.summary_only:
            with open(lang_dir / "counts.json") as f:
                prev = json.load(f)
            if prev.get("k") != ks or prev.get("rankings") != args.rankings:
                raise RuntimeError(f"{lang_dir} has a finished run with k={prev.get('k')}, rankings="
                                   f"{prev.get('rankings')}; use another --out_dir or --overwrite")
        if args.summary_only or (finished and not args.overwrite):
            if finished and not args.summary_only:
                log.info("%s: finished ablation kept (--overwrite redoes it); re-summarizing", lang_dir)
            summarize(lang_dir, tag, args.metric, args.filter, winomt, args.flip_k, args.n_boot)
            continue
        if model is None:
            model, tokenizer = load_model(args.model, dtype=args.dtype, attn_implementation=args.attn_implementation)
            use_chat = resolve_chat(tokenizer, args.chat)
            log.info("model=%s chat_template=%s attn=%s k=%s", args.model, use_chat,
                     model.config._attn_implementation, ks)

        rankings = {}
        for name in args.rankings:
            path = Path(args.attention_dir) / tag / lang / f"ranking_{name}.json"
            with open(path) as f:
                rankings[name] = json.load(f)["ranked_heads"]
        conds = build_conditions(rankings, ks)
        article_ids = gender_article_ids(tokenizer, lang, SCORE_ARTICLES)
        log.info("%s: %d conditions per sentence (own-gender ranking only); article ids male=%s female=%s",
                 lang, len(conds_for(type("E", (), {"gold": "female"})(), conds)),
                 tokenizer.convert_ids_to_tokens(sorted(article_ids["male"])),
                 tokenizer.convert_ids_to_tokens(sorted(article_ids["female"])))

        res_path = lang_dir / "results.tsv"
        for stale in (res_path, lang_dir / "counts.json"):   # unfinished or --overwrite
            if stale.exists():
                stale.unlink()
        counts = {}
        for in_path in args.inputs:
            stem = Path(in_path).stem
            txt = translation_path(args.translations_dir, args.model, stem, lang)
            align = txt.with_suffix(".align")
            if not align.exists():
                raise FileNotFoundError(f"{align} missing - run attention.py first (it creates the alignment)")
            rows, trans, aligns = read_winomt(in_path), read_translations(txt), read_alignments(align)
            if args.limit:
                rows = rows[: args.limit]
            examples = [build_example(tokenizer, r, t, a, args.src_lang, lang, use_chat, i, article_ids)
                        for i, (r, t, a) in enumerate(zip(rows, trans, aligns))]
            usable = [e for e in examples if e.status == "ok" and e.realized_gender is not None]
            counts[stem] = {"total": len(examples), "usable": len(usable)}
            log.info("%s/%s: %d of %d sentences have a gendered article to score", stem, lang,
                     len(usable), len(examples))
            results = run(model, tokenizer, usable, conds, article_ids, args.batch_size, args.seed)
            write_results(res_path, results, stem)
        with open(lang_dir / "counts.json", "w") as f:
            json.dump({"k": ks, "rankings": args.rankings, "inputs": counts,
                       "attn_implementation": model.config._attn_implementation}, f, indent=1)
        summarize(lang_dir, tag, args.metric, args.filter, winomt, args.flip_k, args.n_boot)
        log.info("wrote %s", lang_dir)


if __name__ == "__main__":
    main()
