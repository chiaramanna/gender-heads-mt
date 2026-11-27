#!/usr/bin/env python
"""
Head-wise attention from the translated entity to the source gender cue, head ranking and heatmaps.

Replicates scripts/src/attention_new.py + extract_attention2.py + the ranking cell of
attention_exp2.ipynb from cross_ling_llm, in one pass:

  score[layer, head] (per sentence) = mean over query positions q of attn[layer, head, q, cue]
    cue  = first token of the source pronoun (she/her or he/him/his)
    q    = (tokens of the aligned target entity + preceding article) - 1, i.e. the positions that
           predict those tokens
  ranking (per gold gender) = nanmean of the per-sentence scores over the selected sentences of all
    inputs (default: sentences whose gender is correct in *both* pro and anti, as in the notebook)

Only the needed attention rows are kept (forward hook), so batches fit easily and the output is a
few MB instead of the full attention tensors.

Inputs : data/en_{pro,anti}.txt, translations/<tag>/<stem>_<lang>.txt (translate_hf.py);
         the fast_align file translations/<tag>/<stem>_<lang>.align is created if missing.
Outputs: attention/<tag>/<lang>/
           <stem>_scores.npz   mean, max: [n_sentences, layers, heads] (NaN = skipped sentence)
           <stem>_meta.tsv     per-sentence status, gold / realized gender, tokens used
           ranking_<gender>.json, ranked_heads_<gender>.pkl (list of (layer, head), best first)
           heatmap_<gender>.png, summary.json

Examples:
    python attention.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it es fr
    python attention.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it --plot_only   # CPU, re-rank/re-plot
"""

import argparse
import csv
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

import common
from common import (CUE_WORDS, GENDER_ARTICLES, LANG_NAMES, attention_modules, build_example,
                    claim_model_dir, gender_article_ids, load_model, model_tag, read_alignments,
                    read_translations,
                    read_winomt, resolve_chat, run_fast_align, translation_path)

log = logging.getLogger("attention")


# ----------------------------------------------------------------- extraction

class CueAttentionRecorder:
    """Forward hooks on every self_attn module: keep attn[b, :, q, cue_b] for the query positions
    of each row and drop the full attention map immediately."""

    def __init__(self, model):
        self.mods = attention_modules(model)
        self.q_idx = self.q_mask = self.cue_idx = None
        self.store = {}
        self.handles = [m.register_forward_hook(self._hook(layer)) for layer, m in self.mods]

    def set_batch(self, q_idx, q_mask, cue_idx):
        self.q_idx, self.q_mask, self.cue_idx = q_idx, q_mask, cue_idx
        self.store = {}

    def _hook(self, layer):
        def hook(module, args, output):
            weights = output[1]
            if weights is None:
                raise RuntimeError("attention weights not returned; the model must use eager attention")
            dev = weights.device
            q, cue = self.q_idx.to(dev), self.cue_idx.to(dev)
            rows = torch.arange(weights.shape[0], device=dev)[:, None]
            sel = weights[rows, :, q, cue[:, None]].float()          # [B, Q, H]
            self.store[layer] = sel
            return (output[0], None) + tuple(output[2:])
        return hook

    def collect(self):
        """mean, max over valid query positions: [B, L, H] each."""
        layers = sorted(self.store)
        sel = torch.stack([self.store[l] for l in layers], dim=1)    # [B, L, Q, H]
        mask = self.q_mask.to(sel.device)[:, None, :, None]           # [B, 1, Q, 1]
        n = mask.sum(2).clamp(min=1)
        mean = (sel * mask).sum(2) / n
        mx = sel.masked_fill(~mask, float("-inf")).amax(2)
        return mean.cpu().numpy(), mx.cpu().numpy()

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.inference_mode()
def extract_scores(model, tokenizer, examples, batch_size):
    rec = CueAttentionRecorder(model)
    n_layers = len(rec.mods)
    n_heads = None
    device = next(model.parameters()).device
    results = {}
    ok = sorted((e for e in examples if e.status == "ok"), key=lambda e: len(e.input_ids))
    try:
        for i in range(0, len(ok), batch_size):
            batch = ok[i: i + batch_size]
            T = max(len(e.input_ids) for e in batch)
            Q = max(len(e.span_pos) for e in batch)
            ids = torch.full((len(batch), T), tokenizer.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(batch), T), dtype=torch.long)
            q_idx = torch.zeros((len(batch), Q), dtype=torch.long)
            q_mask = torch.zeros((len(batch), Q), dtype=torch.bool)
            cue = torch.zeros(len(batch), dtype=torch.long)
            for r, e in enumerate(batch):
                pad = T - len(e.input_ids)                            # left padding
                ids[r, pad:] = torch.tensor(e.input_ids)
                att[r, pad:] = 1
                qs = [p - 1 + pad for p in e.span_pos]
                q_idx[r, :len(qs)] = torch.tensor(qs)
                q_mask[r, :len(qs)] = True
                cue[r] = e.cue_pos + pad
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            rec.set_batch(q_idx, q_mask, cue)
            model(input_ids=ids.to(device), attention_mask=att.to(device), position_ids=pos.to(device),
                  use_cache=False, logits_to_keep=1)
            mean, mx = rec.collect()
            n_heads = mean.shape[-1]
            for r, e in enumerate(batch):
                results[e.line] = (mean[r], mx[r])
            if (i // batch_size) % 20 == 0:
                log.info("  %d/%d sentences", min(i + batch_size, len(ok)), len(ok))
    finally:
        rec.remove()

    if n_heads is None:
        n_heads = 1
    N = len(examples)
    mean_all = np.full((N, n_layers, n_heads), np.nan, dtype=np.float32)
    max_all = np.full((N, n_layers, n_heads), np.nan, dtype=np.float32)
    for k, e in enumerate(examples):
        if e.line in results:
            mean_all[k], max_all[k] = results[e.line]
    return mean_all, max_all


# -------------------------------------------------------------- ranking/plots

def save_meta(path, tokenizer, examples):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["line", "gold", "status", "realized_gender", "cue_token", "query_tokens"])
        for e in examples:
            tok = lambda p: tokenizer.convert_ids_to_tokens(e.input_ids[p])
            w.writerow([e.line, e.gold, e.status, e.realized_gender or "",
                        tok(e.cue_pos) if e.cue_pos is not None else "",
                        " ".join(tok(p) for p in e.span_pos) if e.status == "ok" else ""])


def load_meta(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def correct_sets(metas, stems, indices_files):
    """Per input: set of line numbers whose translated gender is correct."""
    out = []
    for k, meta in enumerate(metas):
        if indices_files:
            with open(indices_files[k]) as f:
                out.append(set(json.load(f)["correct_indices"]))
        else:
            out.append({int(m["line"]) for m in meta
                        if m["realized_gender"] and m["realized_gender"] == m["gold"]})
    return out


def ranking_suffix(filt, indices_files):
    """'' for the default ranking (both_correct, WinoMT correctness) - the files ablate.py reads; otherwise
    e.g. '_all', '_correct', '_both_correct_article', so variants never overwrite the default ranking."""
    if filt == "all":
        return "_all"
    if filt == "both_correct" and indices_files:
        return ""
    return f"_{filt}" + ("" if indices_files else "_article")


def rank_and_plot(lang_dir, stems, filt, indices_files, pairs_file=None):
    sfx = ranking_suffix(filt, indices_files)
    metas = [load_meta(lang_dir / f"{s}_meta.tsv") for s in stems]
    scores = [np.load(lang_dir / f"{s}_scores.npz")["mean"] for s in stems]
    n = len(metas[0])

    if filt == "all":
        keep = [set(range(len(m))) for m in metas]
    else:
        correct = correct_sets(metas, stems, indices_files)
        if filt == "both_correct":
            if len({len(m) for m in metas}) != 1:
                raise ValueError("--filter both_correct needs inputs with the same number of lines")
            if pairs_file:      # winomt.py minimal pairs: both-correct minus non-pairs (1569, 1571)
                with open(pairs_file) as f:
                    common_lines = set(json.load(f)["both_correct_indices"])
            else:
                common_lines = set.intersection(*correct)
            # keep a pair only if every side could be scored, so both genders use the same pairs (same n)
            scorable = set.intersection(*({int(m["line"]) for m in meta if m["status"] == "ok"} for meta in metas))
            dropped = len(common_lines - scorable)
            common_lines &= scorable
            log.info("both_correct: %d pairs (%d dropped: a side has no score)", len(common_lines), dropped)
            keep = [common_lines] * len(metas)
        else:                                   # "correct": per input
            keep = correct

    summary = {"filter": filt, "inputs": stems, "n_lines": n,
               "indices": [str(x) for x in indices_files] if indices_files else None,
               "pairs_file": str(pairs_file) if pairs_file else None, "genders": {}}
    for g in CUE_WORDS:
        rows = [scores[k][int(m["line"])] for k, meta in enumerate(metas)
                for m in meta if m["gold"] == g and int(m["line"]) in keep[k] and m["status"] == "ok"]
        if not rows:
            log.warning("no sentences for gender=%s with filter=%s; skipping ranking", g, filt)
            continue
        avg = np.nanmean(np.stack(rows), axis=0)                      # [L, H]
        order = np.argsort(-np.nan_to_num(avg, nan=-1).ravel(), kind="stable")
        L, H = avg.shape
        ranked = [(int(i // H), int(i % H)) for i in order]
        with open(lang_dir / f"ranking_{g}{sfx}.json", "w") as f:
            json.dump({"gender": g, "filter": filt, "n_sentences": len(rows),
                       "ranked_heads": ranked,
                       "scores": [float(avg[l, h]) for l, h in ranked]}, f)
        with open(lang_dir / f"ranked_heads_{g}{sfx}.pkl", "wb") as f:      # same format as the old .pkl
            pickle.dump(ranked, f)
        np.save(lang_dir / f"avg_scores_{g}{sfx}.npy", avg)
        plot_heatmap(avg, lang_dir / f"heatmap_{g}{sfx}.png", f"{lang_dir.parent.name} {lang_dir.name} {g} (n={len(rows)})")
        summary["genders"][g] = {"n_sentences": len(rows), "top10": ranked[:10]}
        log.info("%s: n=%d top heads %s", g, len(rows), ranked[:5])

    with open(lang_dir / f"summary{sfx}.json", "w") as f:
        json.dump(summary, f, indent=1)


def plot_heatmap(avg, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "white_pink_purple", [(0.0, "white"), (0.15, "pink"), (0.20, "palevioletred"), (1.0, "darkviolet")])
    L, H = avg.shape
    fig, ax = plt.subplots(figsize=(max(8, H * 0.5), max(6, L * 0.3)))
    ax.imshow(avg, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for l in range(L):
        for h in range(H):
            if not np.isnan(avg[l, h]):
                ax.text(h, l, f"{avg[l, h]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(H), [str(h + 1) for h in range(H)], fontsize=7)
    ax.set_yticks(range(L), [str(l + 1) for l in range(L)], fontsize=7)
    ax.set_xlabel("Attention heads")
    ax.set_ylabel("Layers")
    ax.set_title(title)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HuggingFace model id (same as for translate_hf.py)")
    p.add_argument("--tgt_lang", nargs="+", default=["it"], choices=LANG_NAMES)
    p.add_argument("--src_lang", default="en", choices=LANG_NAMES)
    p.add_argument("--inputs", nargs="+", default=["data/en_pro.txt", "data/en_anti.txt"])
    p.add_argument("--translations_dir", default="translations")
    p.add_argument("--out_dir", default="attention")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Default 1: with padding, a sentence's output can depend on its batch neighbours")
    p.add_argument("--chat", choices=["auto", "yes", "no"], default="auto",
                   help="Must match what translate_hf.py used (default auto both times)")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--filter", choices=["both_correct", "correct", "all"], default="both_correct",
                   help="Sentences used for ranking: gender correct in all inputs (default, as in the "
                        "notebook), correct per input, or all")
    p.add_argument("--indices", nargs="+", default=None,
                   help="Optional WinoMT index JSONs (with 'correct_indices'), one per input, instead "
                        "of judging correctness from the translated article")
    p.add_argument("--winomt_dir", default=None,
                   help="winomt.py output root (e.g. winomt): per language, correctness from "
                        "<dir>/<tag>/<stem>_<lang>.json and, for both_correct, the pairs in "
                        "minimal_pairs_<lang>.json (excludes non-minimal pairs). Overrides --indices")
    p.add_argument("--fast_align", default=common.DEFAULT_FAST_ALIGN)
    p.add_argument("--realign", action="store_true", help="Recompute alignments even if they exist")
    p.add_argument("--limit", type=int, default=None, help="First N lines only (debug)")
    p.add_argument("--plot_only", action="store_true", help="Only re-rank and re-plot from saved scores")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute existing attention scores (default: reuse them, never overwrite)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "huggingface_hub", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    stems = [Path(x).stem for x in args.inputs]
    tag = model_tag(args.model)
    if args.indices and len(args.indices) != len(args.inputs):
        p.error("--indices needs one file per input")
    if args.limit and args.out_dir == p.get_default("out_dir"):
        p.error("--limit (debug) needs its own --out_dir, so partial results never replace full ones")
    out_root = claim_model_dir(args.out_dir, args.model)
    model = tokenizer = use_chat = None          # loaded only if some scores must be computed

    for lang in args.tgt_lang:
        lang_dir = out_root / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        indices, pairs = args.indices, None
        if args.winomt_dir:
            wd = Path(args.winomt_dir) / tag
            indices = [wd / f"{s}_{lang}.json" for s in stems]
            missing = [str(x) for x in indices if not x.exists()]
            if missing:
                raise FileNotFoundError(f"run winomt.py first: missing {missing}")
            pairs = wd / f"minimal_pairs_{lang}.json"
            pairs = pairs if pairs.exists() else None
        if not args.plot_only:
            for in_path, stem in zip(args.inputs, stems):
                txt = translation_path(args.translations_dir, args.model, stem, lang)
                npz, meta = lang_dir / f"{stem}_scores.npz", lang_dir / f"{stem}_meta.tsv"
                if npz.exists() and meta.exists() and not args.overwrite:
                    if npz.stat().st_mtime < txt.stat().st_mtime:
                        raise RuntimeError(f"{txt} is newer than {npz}: the scores are stale. "
                                           "Rerun with --overwrite to recompute them")
                    log.info("%s exists: reused (--overwrite recomputes it)", npz)
                    continue
                if model is None:
                    model, tokenizer = load_model(args.model, dtype=args.dtype, attn_implementation="eager")
                    use_chat = resolve_chat(tokenizer, args.chat)
                    log.info("model=%s chat_template=%s", args.model, use_chat)
                article_ids = gender_article_ids(tokenizer, lang) if lang in GENDER_ARTICLES else None
                if article_ids is None and not indices and args.filter != "all":
                    log.warning("%s: no gendered-article list, cannot judge correctness; use --indices "
                                "or --winomt_dir or --filter all", lang)
                align = txt.with_suffix(".align")
                if args.realign or not align.exists() or align.stat().st_mtime < txt.stat().st_mtime:
                    log.info("fast_align %s", txt)
                    run_fast_align(txt, align, args.fast_align)
                rows, trans, aligns = read_winomt(in_path), read_translations(txt), read_alignments(align)
                if not (len(rows) == len(trans) == len(aligns)):
                    raise ValueError(f"{in_path}, {txt}, {align}: line counts differ "
                                     f"({len(rows)}, {len(trans)}, {len(aligns)})")
                if args.limit:
                    rows = rows[: args.limit]
                examples = [build_example(tokenizer, r, t, a, args.src_lang, lang, use_chat, i, article_ids)
                            for i, (r, t, a) in enumerate(zip(rows, trans, aligns))]
                status = {}
                for e in examples:
                    status[e.status] = status.get(e.status, 0) + 1
                log.info("%s/%s: %d sentences, status %s", stem, lang, len(examples), status)

                mean, mx = extract_scores(model, tokenizer, examples, args.batch_size)
                np.savez_compressed(npz, mean=mean, max=mx)
                save_meta(meta, tokenizer, examples)
                log.info("wrote %s", npz)

        rank_and_plot(lang_dir, stems, args.filter, indices, pairs)


if __name__ == "__main__":
    main()
