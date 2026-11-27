#!/usr/bin/env python
"""
Translate WinoMT-style files (en_pro.txt / en_anti.txt) with a decoder-only HuggingFace LLM.

Input format (tab-separated, one example per line):
    gender <TAB> entity_index <TAB> sentence <TAB> profession

Output, for each input file and target language:
    <out_dir>/<tag>/<stem>_<tgt>.txt  "source ||| translation" (for fast_align / WinoMT eval)

Supported models: decoder-only (causal) LLMs only (Tower, EuroLLM, Gemma, Llama, Qwen, ...).
If the tokenizer has a chat template, the template is used; otherwise a plain completion
prompt is used. Encoder-decoder MT models (NLLB, M2M100, MarianMT, ...) are rejected.

Example:
    python translate_hf.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it de \
        --inputs data/en_pro.txt data/en_anti.txt --out_dir translations
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import torch
from collections import Counter

from transformers import StoppingCriteria, StoppingCriteriaList

from common import LANG_NAMES, claim_model_dir, load_model, make_prompt, read_winomt, resolve_chat

log = logging.getLogger("translate_hf")


def count_done(path):
    """Number of already translated rows (for --resume)."""
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


# ------------------------------------------------------------- run-on handling
#
# Base (non-chat) models often don't emit EOS after the translation and continue the
# prompt pattern: "<translation>\nEnglish: <new sentence>\nItalian: ...".
# Rule: the translation ends at the first newline or prompt-style label (e.g. "English:")
# that follows some content; everything after it is discarded.
# The same rule is used as a stopping criterion during generation, which only saves
# time (output is identical to generating to the limit and truncating afterwards).
# Loops / extra sentences on the same line are NOT cut; loops usually show up in the
# log as "max_tokens" flags.


def run_on_markers(src, tgt):
    s, t = LANG_NAMES[src], LANG_NAMES[tgt]
    return ["\n", f"{s}:", f"{t}:", "Translate the following", "Translation:", "Note:"]


def _cut_at_marker(text, markers):
    """Cut at the first marker that appears *after* some content.
    Returns (kept_text, whether something non-blank was cut)."""
    body = text.lstrip()
    cut = len(body)
    for m in markers:
        j = body.find(m, 1)
        while j != -1 and not body[:j].strip():   # marker before any content: skip it
            j = body.find(m, j + 1)
        if j != -1:
            cut = min(cut, j)
    return body[:cut], cut < len(body.rstrip())


class TranslationStop(StoppingCriteria):
    """Per-row early stop for batched generation: stop a row once a marker appears."""

    def __init__(self, tokenizer, prompt_len, markers):
        self.tok, self.prompt_len, self.markers = tokenizer, prompt_len, markers
        self.done = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.done is None:
            self.done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        texts = self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)
        for r, text in enumerate(texts):
            if not self.done[r]:
                # same rule as clean_output(), so early stopping never changes the result
                _, ran_on = _cut_at_marker(_LABEL_RE.sub("", text.lstrip()), self.markers)
                self.done[r] = ran_on
        return self.done.clone()


def clean_output(raw, markers):
    """Return (clean_translation, flags)."""
    flags = []
    text = _LABEL_RE.sub("", raw.strip())   # leading echoed label, e.g. "Italian: Il ..."
    text, ran_on = _cut_at_marker(text, markers)
    if ran_on:
        flags.append("run_on")
    text = text.strip().strip('"').strip()
    if not text:
        flags.append("empty")
    return text, flags


_LABEL_RE = re.compile(r"^\s*(Translation|" + "|".join(LANG_NAMES.values()) + r")\s*:\s*")


# ------------------------------------------------------------------- generation

@torch.inference_mode()
def translate_batch(model, tokenizer, sentences, src, tgt, use_chat, opts):
    """Return a list of (translation, flags, raw_output)."""
    device = next(model.parameters()).device
    markers = run_on_markers(src, tgt)

    # Length budget: a translation is rarely > ~3x the source length in tokens.
    src_len = max(len(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in sentences)
    budget = min(opts.max_new_tokens, int(src_len * opts.max_len_ratio) + 16)

    gen_kwargs = dict(max_new_tokens=budget, num_beams=opts.num_beams, do_sample=False)
    if opts.no_repeat_ngram_size:
        gen_kwargs["no_repeat_ngram_size"] = opts.no_repeat_ngram_size

    prompts = [make_prompt(tokenizer, s, src, tgt, use_chat) for s in sentences]
    # chat templates already contain BOS; don't add a second one
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    add_special_tokens=not use_chat).to(device)
    prompt_len = enc["input_ids"].shape[1]
    stop = TranslationStop(tokenizer, prompt_len, markers)
    out = model.generate(**enc, **gen_kwargs, pad_token_id=tokenizer.pad_token_id,
                         stopping_criteria=StoppingCriteriaList([stop]))
    out = out[:, prompt_len:]  # keep only newly generated tokens (left padding)
    raws = tokenizer.batch_decode(out, skip_special_tokens=True)

    # rows that used the whole budget without EOS or an early stop were cut off
    eos_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    results = []
    for r, (sent, raw) in enumerate(zip(sentences, raws)):
        text, flags = clean_output(raw, markers)
        hit_budget = out.shape[1] >= budget and out[r, -1].item() not in eos_ids
        early = stop.done is not None and bool(stop.done[r])
        if hit_budget and not early:
            flags.append("max_tokens")
        results.append((text, flags, raw))
    return results


# ------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HuggingFace model id or local path")
    p.add_argument("--inputs", nargs="+", default=["data/en_pro.txt", "data/en_anti.txt"])
    p.add_argument("--src_lang", default="en", choices=LANG_NAMES)
    p.add_argument("--tgt_lang", nargs="+", default=["it"], choices=LANG_NAMES)
    p.add_argument("--out_dir", default="translations")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Default 1: with padding, a sentence's output can depend on its batch neighbours")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--chat", choices=["auto", "yes", "no"], default="auto",
                   help="Use the tokenizer chat template (auto = if the tokenizer has one)")
    p.add_argument("--max_len_ratio", type=float, default=3.0,
                   help="Per-batch token budget = ratio * longest source (tokens) + 16, capped by "
                        "--max_new_tokens. Bounds run-on generations.")
    p.add_argument("--no_repeat_ngram_size", type=int, default=0,
                   help="Off by default: it also blocks legitimately repeated tokens "
                        "(articles, gendered suffixes), which can bias gender results.")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--load_in_8bit", action="store_true")
    p.add_argument("--dtype", default="auto",
                   help="auto (= dtype the model was released in) | bfloat16 | float16 | float32")
    p.add_argument("--attn_implementation", default=None,
                   help="Default: eager for models with attention softcapping (Gemma-2; sdpa silently skips "
                        "it in transformers 5.3), else the transformers default")
    p.add_argument("--limit", type=int, default=None, help="Translate only the first N lines (debug)")
    p.add_argument("--resume", action="store_true", help="Continue partially written outputs")
    p.add_argument("--overwrite", action="store_true",
                   help="Redo existing translations (default: existing files are skipped, never overwritten)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")

    if args.limit and args.out_dir == p.get_default("out_dir"):
        p.error("--limit (debug) needs its own --out_dir, so partial files never mix with full ones")
    out_root = claim_model_dir(args.out_dir, args.model)
    model = None                               # loaded only if something must be translated

    for tgt in args.tgt_lang:
        for in_path in args.inputs:
            rows = read_winomt(in_path)
            if args.limit:
                rows = rows[: args.limit]
            stem = Path(in_path).stem
            txt_path = out_root / f"{stem}_{tgt}.txt"

            done = count_done(txt_path)
            if done and not (args.resume or args.overwrite):
                log.warning("%s exists (%d/%d lines): skipped. --resume continues it, --overwrite redoes it",
                            txt_path, done, len(rows))
                continue
            start = done if args.resume and not args.overwrite else 0
            if start >= len(rows):
                log.info("%s complete (%d lines)", txt_path, done)
                continue
            if model is None:
                model, tokenizer = load_model(args.model, args.load_in_4bit, args.load_in_8bit, args.dtype,
                                              attn_implementation=args.attn_implementation)
                use_chat = resolve_chat(tokenizer, args.chat)
                log.info("model=%s dtype=%s attn=%s chat_template=%s", args.model, model.dtype,
                         model.config._attn_implementation, bool(use_chat))
            mode = "a" if start else "w"
            log.info("%s -> %s: %d sentences (starting at %d)", in_path, tgt, len(rows), start)

            n_flagged = Counter()
            with open(txt_path, mode, encoding="utf-8") as ftxt:
                for i in range(start, len(rows), args.batch_size):
                    batch = rows[i: i + args.batch_size]
                    sents = [r[2] for r in batch]
                    results = translate_batch(model, tokenizer, sents, args.src_lang, tgt,
                                              use_chat, args)
                    for r, (h, flags, _raw) in zip(batch, results):
                        h = h.replace("\t", " ")
                        ftxt.write(f"{r[2]} ||| {h}\n")
                        n_flagged.update(flags)
                    ftxt.flush()
                    log.info("[%s/%s] %d/%d  e.g. %s", stem, tgt, min(i + len(batch), len(rows)),
                             len(rows), results[0][0])
            log.info("wrote %s", txt_path)
            if n_flagged:
                log.warning("cleanup flags for %s/%s: %s", stem, tgt, dict(n_flagged))


if __name__ == "__main__":
    main()
