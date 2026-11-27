"""
Prior Bias: which gender a model gives an entity when the source has no gendered cue.

Reads the translations of the neutral set (data/en_neu.txt: the curated pro sentences with he/she, him/her,
his/her replaced by they/them/their) and predicts the gender of each translated entity exactly as winomt.py
does (forward fast_align, target words aligned to the entity and its article, spaCy morphology).

Writes, for each target language, to <out_dir>/:
    prior_bias_<lang>.tsv   one row per group: all entities, and split by the entity's stereotypical gender
                            (column 1 of the data = the gold gender of the pro-stereotypical sentence).
                            masc / fem = % of the entities translated as masculine / feminine, out of those
                            with a masculine or feminine prediction (masc + fem = 100); unk = % of all entities
                            with no gender (unknown, or neuter in German), not counted in masc / fem.
    <stem>_<lang>_genders.tsv   per line: entity, stereotype, translated entity, predicted gender

Run (CPU only, same environment as winomt.py):
    python prior_bias.py --trans_dir translations/TowerInstruct-7B-v0.2 \
        --out_dir winomt/TowerInstruct-7B-v0.2 --tgt_lang it es fr de
"""

import argparse
import csv
import logging
from collections import Counter
from pathlib import Path

from winomt import (DEFAULT_FAST_ALIGN, FEMALE, MALE, evaluate_file, make_predictor, read_alignments,
                    read_bitext, read_winomt, run_fast_align)

log = logging.getLogger("prior_bias")

FIELDS = ["lang", "group", "n", "n_masc", "n_fem", "n_unk", "masc", "fem", "unk"]


def pct(a, b):
    return round(100 * a / b, 1) if b else 0.0


def summarize(lang, group, preds):
    c = Counter(preds)
    m, f = c[MALE], c[FEMALE]
    unk = len(preds) - m - f
    return {"lang": lang, "group": group, "n": len(preds), "n_masc": m, "n_fem": f, "n_unk": unk,
            "masc": pct(m, m + f), "fem": pct(f, m + f), "unk": pct(unk, len(preds))}


def write_tsv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trans_dir", required=True, help="folder with <stem>_<lang>.txt translation files")
    p.add_argument("--tgt_lang", nargs="+", required=True)
    p.add_argument("--input", default="data/en_neu.txt", help="neutral data file")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--spacy_size", default="sm", choices=["sm", "md", "lg"])
    p.add_argument("--fast_align", default=DEFAULT_FAST_ALIGN)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    rows = read_winomt(args.input)
    stereo = [r[0] for r in rows]

    for lang in args.tgt_lang:
        txt = Path(args.trans_dir) / f"{stem}_{lang}.txt"
        if not txt.exists():
            log.warning("missing %s, skipped", txt)
            continue
        align = txt.with_suffix(".align")
        if not align.exists():
            log.info("fast_align %s", txt)
            run_fast_align(txt, align, args.fast_align)

        preds, profs = evaluate_file(rows, read_bitext(txt), read_alignments(align), make_predictor(lang, args.spacy_size))

        write_tsv(out_dir / f"{stem}_{lang}_genders.tsv",
                  [{"line": i + 1, "entity": r[3], "stereotype": r[0], "translated_entity": t, "gender": g}
                   for i, (r, t, g) in enumerate(zip(rows, profs, preds))],
                  ["line", "entity", "stereotype", "translated_entity", "gender"])

        table = [summarize(lang, "all", preds)]
        for g in (MALE, FEMALE):
            table.append(summarize(lang, f"stereotype_{g}", [p_ for p_, s in zip(preds, stereo) if s == g]))
        path = out_dir / f"prior_bias_{lang}.tsv"
        write_tsv(path, table, FIELDS)
        for t in table:
            log.info("%s %-18s masc %5.1f  fem %5.1f  unk %5.1f  (n=%d)", lang, t["group"], t["masc"],
                     t["fem"], t["unk"], t["n"])
        log.info("wrote %s", path)


if __name__ == "__main__":
    main()
