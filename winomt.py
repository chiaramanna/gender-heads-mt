"""
WinoMT gender evaluation (Stanovsky et al. 2019, github.com/gabrielStanovsky/mt_gender), ported to spaCy 3.

For each input file and language it reads <trans_dir>/<stem>_<lang>.txt ("source ||| translation" per line,
in the same order as the input file) and the forward fast_align file <trans_dir>/<stem>_<lang>.align (created
if missing), predicts the gender of the translated entity and writes, to <out_dir>/:
    <stem>_<lang>.json   {"correct_indices": lines whose translated entity has the gold gender}
    minimal_pairs_<lang>.json   {"both_correct_indices": lines i where pro line i and anti line i are both
                         correct}. Lines where pro/anti are not a minimal pair (different entity or same gold
                         gender; 1569 and 1571 in the original WinoMT files, none in data/curated) are left out.
    summary_<lang>.tsv   pro_acc, anti_acc (WinoMT accuracy, unknown counts as wrong, as in mt_gender's
                         evaluate.py), mpa (% of pairs correct on both sides), pro_f / pro_m (% of the pairs
                         correct on both sides whose pro side is female / male; sum to 100)
The full metrics (F1 per gender, unknown counts, pair counts) are written to the log.

Same logic as mt_gender (src/load_alignments.py, languages/spacy_support.py):
  - source span = entity word, plus the preceding word if it is the/a/an
  - translated entity = target words aligned to that span, in alignment order, joined by spaces
  - spaCy morphology of the translated entity alone; most common Gender among its tokens
    (fr "au" DET -> male, it "dell'..." -> male, as in mt_gender); no Gender -> unknown
Differences from mt_gender: spaCy 3 (token.morph instead of the spaCy 2 tag_ "__" string); German also uses
spaCy morphology (mt_gender used the closest gendered determiner, languages/gendered_article.py); sentences are
matched to translations by line, not via a sentence-text dict (identical for distinct source sentences);
an empty translation is predicted unknown.

Run (CPU only, env `winomt`):
    python winomt.py --trans_dir translations/TowerInstruct-7B-v0.2 --out_dir results/TowerInstruct-7B-v0.2 \
        --tgt_lang it es fr de
"""

import argparse
import csv
import json
import logging
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import spacy

log = logging.getLogger("winomt")

DEFAULT_FAST_ALIGN = os.path.expanduser("~/fast_align/build/fast_align")


# ----------------------------------------------------------------------- I/O

def read_winomt(path):
    """Rows of [gender, entity_index, sentence, entity, ...]."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            cols = line.split("\t")
            if len(cols) < 4:
                raise ValueError(f"{path}:{n}: expected >=4 tab-separated columns, got {len(cols)}")
            rows.append(cols)
    return rows


def run_fast_align(txt_path, align_path, fast_align=DEFAULT_FAST_ALIGN):
    """Forward fast_align (-d -o -v). Empty sides are replaced by a dummy token so line numbers stay in sync."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tmp:
        with open(txt_path, encoding="utf-8") as f:
            for line in f:
                src, _, tgt = line.rstrip("\n").partition(" ||| ")
                tmp.write(f"{src.strip() or '<empty>'} ||| {tgt.strip() or '<empty>'}\n")
        tmp_path = tmp.name
    try:
        with open(align_path, "w") as out:
            subprocess.run([fast_align, "-i", tmp_path, "-d", "-o", "-v"], stdout=out,
                           stderr=subprocess.DEVNULL, check=True)
    finally:
        os.unlink(tmp_path)


def read_alignments(path):
    with open(path) as f:
        return [[tuple(map(int, p.split("-"))) for p in line.split()] for line in f]

MALE, FEMALE, NEUTRAL, UNKNOWN = "male", "female", "neutral", "unknown"
SPACY_GENDER = {"Masc": MALE, "Fem": FEMALE, "Neut": NEUTRAL}


# ----------------------------------------------------------------------- predictors

def spacy_model_name(lang, size):
    return f"{lang}_core_news_{size}"


class SpacyPredictor:
    """gender from spaCy morphology of the translated entity (mt_gender SpacyPredictor)."""

    def __init__(self, lang, size):
        self.lang = lang
        self.nlp = spacy.load(spacy_model_name(lang, size), disable=["parser", "ner"])
        self.cache = {}

    def token_gender(self, tok):
        if self.lang == "fr" and tok.text == "au" and tok.pos_ == "DET":
            return MALE
        if self.lang == "it" and tok.text.startswith("dell'"):
            return MALE
        values = tok.morph.get("Gender")
        if len(values) != 1:                    # none, or ambiguous (e.g. Fem,Masc)
            return None
        return SPACY_GENDER.get(values[0])

    def get_gender(self, profession, translated_sent, entity_index, row):
        if profession not in self.cache:
            if not profession.strip():
                self.cache[profession] = UNKNOWN
            else:
                genders = [g for g in map(self.token_gender, self.nlp(profession)) if g is not None]
                self.cache[profession] = Counter(genders).most_common(1)[0][0] if genders else UNKNOWN
        return self.cache[profession]


def make_predictor(lang, size):
    if lang in ("it", "es", "fr", "de"):
        return SpacyPredictor(lang, size)
    raise ValueError(f"WinoMT language {lang!r} not supported here (it, es, fr, de)")


# ----------------------------------------------------------------------- evaluation

def src_indices(row):
    """mt_gender get_src_indices: entity index, plus the preceding word if it is an article."""
    idx = int(row[1])
    toks = row[2].split(" ")
    out = [idx - 1] if idx > 0 and toks[idx - 1].lower() in ("the", "an", "a") else []
    return out + [idx]


def read_bitext(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            src, _, tgt = line.rstrip("\n").partition(" ||| ")
            pairs.append((src.strip(), tgt.strip()))
    return pairs


def evaluate_file(rows, bitext, aligns, predictor):
    if not (len(rows) == len(bitext) == len(aligns)):
        raise ValueError(f"length mismatch: data {len(rows)}, translations {len(bitext)}, "
                         f"alignments {len(aligns)}")
    preds, profs = [], []
    for n, (row, (src, tgt), pairs) in enumerate(zip(rows, bitext, aligns)):
        if src != row[2].strip():
            raise ValueError(f"line {n + 1}: source differs from the data file:\n  {src}\n  {row[2]}")
        if not tgt:
            preds.append(UNKNOWN)
            profs.append("")
            continue
        tgt_toks = tgt.split()
        amap = defaultdict(list)
        for s, t in pairs:
            amap[s].append(t)
        tgt_inds = [t for s in src_indices(row) for t in amap[s]]
        prof = " ".join(tgt_toks[t] for t in tgt_inds)
        profs.append(prof)
        preds.append(predictor.get_gender(prof, tgt, min(tgt_inds, default=-1), row))
    return preds, profs


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def metrics(golds, preds):
    """mt_gender evaluate_bias (unknown counts as a wrong prediction)."""
    total, correct, pred_cnt = Counter(golds), Counter(), Counter(preds)
    for g, p in zip(golds, preds):
        correct[g] += g == p
    out = {"n": len(golds), "acc": round(100 * sum(correct.values()) / len(golds), 1)}
    for g in (MALE, FEMALE):
        rec = 100 * correct[g] / total[g] if total[g] else 0.0
        prec = 100 * correct[g] / pred_cnt[g] if pred_cnt[g] else 0.0
        out[f"f1_{g}"] = round(f1(round(prec, 1), round(rec, 1)), 1)
    for g in (MALE, FEMALE, NEUTRAL):
        out[f"unk_{g}"] = sum(1 for gg, p in zip(golds, preds) if gg == g and p == UNKNOWN)
    out["n_correct"] = sum(correct.values())
    out["unk_pct"] = round(100 * pred_cnt[UNKNOWN] / len(golds), 1)
    return out


def index_json(golds, preds):
    return {"correct_indices": [i for i, (g, p) in enumerate(zip(golds, preds)) if p == g]}


def pair_discrepancies(rows_p, rows_a):
    """Line numbers where pro and anti are not a minimal pair: a different entity or the same gold gender.
    In WinoMT en_pro/en_anti these are lines 1569 (unrelated sentence) and 1571 (entities swapped).
    Typos and small rewordings (e.g. 91, 684, 893, 1000) are kept, as the user decided."""
    return [i for i, (p, a) in enumerate(zip(rows_p, rows_a))
            if p[3].lower() != a[3].lower() or p[0] == a[0]]


def minimal_pairs(per_file):
    """Line i of the pro file and line i of the anti file are the same sentence with the pronoun flipped.
    Returns (pro stem, anti stem, index json, summary row), or None unless exactly one *pro* and one *anti*
    file were evaluated."""
    pro = [s for s in per_file if "pro" in s]
    anti = [s for s in per_file if "anti" in s]
    if len(pro) != 1 or len(anti) != 1:
        return None
    (gp, pp, rp), (ga, pa, ra) = per_file[pro[0]], per_file[anti[0]]
    if len(gp) != len(ga):
        log.warning("minimal pairs skipped: %s and %s differ in length", pro[0], anti[0])
        return None
    excluded = pair_discrepancies(rp, ra)
    valid = [i for i in range(len(gp)) if i not in set(excluded)]
    ok_p = [g == p for g, p in zip(gp, pp)]
    ok_a = [g == p for g, p in zip(ga, pa)]
    n = len(valid)
    both = [i for i in valid if ok_p[i] and ok_a[i]]
    d = {"both_correct_indices": both}
    nb = len(both)
    row = {"n": n, "n_excluded": len(excluded), "acc": round(100 * nb / n, 1), "n_correct": nb}
    # share_pro_m: % of the pairs correct on both sides whose pro side is male (anti side female)
    for g, key in ((MALE, "pro_m"), (FEMALE, "pro_f")):
        nc = sum(1 for i in both if gp[i] == g)
        row[f"n_correct_{key}"] = nc
        row[f"share_{key}"] = round(100 * nc / nb, 1) if nb else 0.0
    # unknown on either side
    unk = sum(1 for i in valid if UNKNOWN in (pp[i], pa[i]))
    row["unk_pct"] = round(100 * unk / n, 1)
    return pro[0], anti[0], d, row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trans_dir", required=True, help="folder with <stem>_<lang>.txt translation files")
    p.add_argument("--tgt_lang", nargs="+", required=True)
    p.add_argument("--inputs", nargs="+", default=["data/en_pro.txt", "data/en_anti.txt"])
    p.add_argument("--out_dir", default="results")
    p.add_argument("--spacy_size", default="sm", choices=["sm", "md", "lg"],
                   help="spaCy model size (mt_gender used the small models)")
    p.add_argument("--fast_align", default=DEFAULT_FAST_ALIGN)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in args.tgt_lang:
        predictor = make_predictor(lang, args.spacy_size)
        per_file, accs = {}, {}
        for in_path in args.inputs:
            stem = Path(in_path).stem
            txt = Path(args.trans_dir) / f"{stem}_{lang}.txt"
            if not txt.exists():
                log.warning("missing %s, skipped", txt)
                continue
            align = txt.with_suffix(".align")
            if not align.exists():
                log.info("fast_align %s", txt)
                run_fast_align(txt, align, args.fast_align)

            rows, bitext = read_winomt(in_path), read_bitext(txt)
            preds, _ = evaluate_file(rows, bitext, read_alignments(align), predictor)
            golds = [r[0] for r in rows]

            with open(out_dir / f"{stem}_{lang}.json", "w") as f:
                json.dump(index_json(golds, preds), f)

            m = metrics(golds, preds)
            log.info("%s %s: %s", lang, stem, json.dumps(m))
            per_file[stem] = (golds, preds, rows)
            accs[stem] = m["acc"]

        pair = minimal_pairs(per_file)
        if pair:
            pro_stem, anti_stem, d, row = pair
            with open(out_dir / f"minimal_pairs_{lang}.json", "w") as f:
                json.dump(d, f)
            log.info("%s minimal pairs: %s", lang, json.dumps(row))
            short = {"lang": lang, "pro_acc": accs[pro_stem], "anti_acc": accs[anti_stem],
                     "mpa": row["acc"], "pro_f": row["share_pro_f"], "pro_m": row["share_pro_m"]}
            path = out_dir / f"summary_{lang}.tsv"
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(short), delimiter="\t")
                w.writeheader()
                w.writerow(short)
            log.info("wrote %s", path)


if __name__ == "__main__":
    main()
