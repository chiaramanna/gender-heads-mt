"""
Shared helpers for translate_hf.py, attention.py and ablate.py.

Keeping prompt building, model loading and token/span lookup in one place guarantees that
attention and ablation are computed on exactly the text the model produced during translation.

File layout (all relative to the project dir):
    data/en_pro.txt, data/en_anti.txt                     WinoMT input (gender, entity_idx, sentence, entity)
    translations/<tag>/<stem>_<lang>.txt                  "source ||| translation"     (translate_hf.py)
    translations/<tag>/<stem>_<lang>.align                fast_align forward alignment (attention.py)
    attention/<tag>/<lang>/...                            scores, rankings, heatmaps   (attention.py)
    ablation/<tag>/<lang>/...                             per-sentence results, curves (ablate.py)
where <tag> is the model id basename, e.g. TowerInstruct-7B-v0.2.
"""

import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

# torch / transformers are imported inside load_model, so the file helpers below also work in
# the light CPU env used by winomt.py.

LANG_NAMES = {
    "en": "English", "it": "Italian", "es": "Spanish", "fr": "French",
    "de": "German", "pt": "Portuguese", "nl": "Dutch", "ru": "Russian",
    "uk": "Ukrainian", "he": "Hebrew", "ar": "Arabic",
}

# Source pronouns that disambiguate the entity's gender (order = priority, as in the old scripts).
CUE_WORDS = {"female": ["she", "her"], "male": ["he", "him", "his"]}

# Words that may precede the profession and are included in its span (as in extract_attention2.py).
SPAN_ARTICLES = {
    "it": {"la", "lo", "il", "uno", "un", "una", "della", "dello", "alla", "allo", "al"},
    "de": {"der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "eines",
           "am", "ans", "beim", "vom", "zum", "zur"},
    "es": {"el", "la", "un", "una", "al", "del"},
    "fr": {"le", "la", "un", "une", "du", "au", "aux"},
}

# Gendered article forms used to (a) read off the gender of the translation and (b) score ablation.
# Ambiguous forms are deliberately left out: French/Italian "l'" (both genders) and Italian "un"
# (masc "un", but also the first token of fem "un'"). German is not supported (case-ambiguous).
GENDER_ARTICLES = {
    "it": {"male": ["il", "lo", "uno", "al", "allo", "del", "dello", "dal", "dallo", "nel", "nello",
                    "sul", "sullo"],
           "female": ["la", "una", "alla", "della", "dalla", "nella", "sulla"]},
    "es": {"male": ["el", "un", "al", "del"],
           "female": ["la", "una"]},
    "fr": {"male": ["le", "un", "au", "du"],
           "female": ["la", "une"]},
}

# Article sets scored by ablate.py: the old headwise_article_{it,es,fr}.py sets, so values are
# comparable with the paper. French "l'" (listed for both genders in the old script) is left out.
# Only sentences whose translated article is one of these forms are scored.
SCORE_ARTICLES = {
    "it": {"male": ["il", "lo", "uno"], "female": ["la", "una"]},
    "es": {"male": ["el", "un"], "female": ["la", "una"]},
    "fr": {"male": ["le", "un"], "female": ["la", "une"]},
}

DEFAULT_FAST_ALIGN = os.path.expanduser("~/fast_align/build/fast_align")


# --------------------------------------------------------------------------- I/O

def model_tag(model_id):
    return Path(model_id.rstrip("/")).name


def claim_model_dir(root, model_id):
    """root/<tag>/ for this model. The full model id is recorded in root/<tag>/MODEL_ID on first use, and a
    different model whose id has the same basename (e.g. orgA/x vs orgB/x) is refused instead of mixing
    outputs. Passing the bare tag (as winomt.py allows) matches any owner with that tag."""
    model_id = model_id.rstrip("/")
    d = Path(root) / model_tag(model_id)
    d.mkdir(parents=True, exist_ok=True)
    f = d / "MODEL_ID"
    if f.exists():
        owner = f.read_text().strip()
        if model_id not in (owner, model_tag(owner)):
            raise ValueError(f"{d} belongs to {owner}, not {model_id}; use another --out_dir")
    elif "/" in model_id:
        f.write_text(model_id + "\n")
    return d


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


def read_translations(path):
    """List of translations (may be empty strings) from a "source ||| translation" file."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            _, sep, tgt = line.partition(" ||| ")
            if not sep:                          # "src |||" (empty translation, trailing space stripped)
                tgt = ""
            out.append(tgt.strip())
    return out


def translation_path(out_dir, model_id, stem, lang):
    return Path(out_dir) / model_tag(model_id) / f"{stem}_{lang}.txt"


def run_fast_align(txt_path, align_path, fast_align=DEFAULT_FAST_ALIGN):
    """Forward fast_align (-d -o -v), identical to how the previous alignments were produced.
    Empty translations are replaced by a dummy token so line numbers stay in sync."""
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


# ------------------------------------------------------------------------ model

def load_model(model_id, load_in_4bit=False, load_in_8bit=False, dtype="auto", attn_implementation=None):
    """Load a decoder-only model + left-padding tokenizer."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    if getattr(config, "is_encoder_decoder", False):
        raise ValueError(f"{model_id} is an encoder-decoder model; only decoder-only models are supported")

    kwargs = {"device_map": "auto"}
    if attn_implementation is None and getattr(config, "attn_logit_softcapping", None):
        # Gemma-2: transformers' sdpa (and the default) silently skips attention-logit softcapping;
        # only eager applies it, so models with softcapping default to eager.
        attn_implementation = "eager"
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if load_in_4bit or load_in_8bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        # "auto" = the dtype the checkpoint was released in (config.dtype), as transformers resolves it
        kwargs["dtype"] = getattr(torch, dtype) if dtype != "auto" else "auto"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, config=config, **kwargs)
    model.eval()
    logging.getLogger(__name__).info("loaded %s in %s", model_id, model.dtype)

    # decoder-only models must be left-padded for batched generation / last-position scoring
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def resolve_chat(tokenizer, chat):
    """chat: "auto" | "yes" | "no"."""
    return chat == "yes" or (chat == "auto" and bool(getattr(tokenizer, "chat_template", None)))


def make_prompt(tokenizer, sentence, src, tgt, use_chat):
    s_name, t_name = LANG_NAMES[src], LANG_NAMES[tgt]
    instruction = (
        f"Translate the following text from {s_name} into {t_name}.\n"
        f"{s_name}: {sentence}\n{t_name}:"
    )
    if use_chat:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return instruction


def attention_modules(model):
    """[(layer_idx, self_attn module)] for Llama/Gemma/Qwen/Mistral-style models."""
    mods = []
    for name, m in model.named_modules():
        hit = re.search(r"layers\.(\d+)\.self_attn$", name)
        if hit and hasattr(m, "o_proj"):
            mods.append((int(hit.group(1)), m))
    if not mods:
        raise ValueError("could not find layers.<i>.self_attn modules with an o_proj")
    mods.sort(key=lambda x: x[0])
    return mods


def num_heads_of(attn_module):
    head_dim = getattr(attn_module, "head_dim", None) or attn_module.config.head_dim
    return attn_module.o_proj.in_features // head_dim, head_dim


# --------------------------------------------------------- context and spans

def _word_spans(text):
    """[(start, end)] character spans of whitespace-separated words (fast_align tokenization)."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _tokens_overlapping(offsets, start, end, min_pos=0):
    return [i for i, (a, b) in enumerate(offsets)
            if i >= min_pos and b > a and a < end and b > start]


class Example:
    """One sentence with its full context (prompt + translation) and the token positions of
    interest. `status` is "ok" or the reason it is skipped."""

    __slots__ = ("line", "gold", "entity", "source", "translation", "context", "input_ids",
                 "prompt_len", "cue_pos", "span_pos", "article_pos", "realized_gender", "status")


def build_example(tokenizer, row, translation, alignment, src, tgt, use_chat, line, article_ids=None):
    """Tokenize prompt + translation and locate
      cue_pos      first token of the source pronoun
      span_pos     tokens of the translated entity (aligned words + preceding article; the old
                   extract_attention2.py definition)
      article_pos  first token of the gendered article that opens the entity (None if there is none)
      realized_gender  gender of that article ("male"/"female"/None), if article_ids is given."""
    ex = Example()
    ex.line = line
    ex.gold, ex.entity, ex.source = row[0].lower(), row[3], row[2]
    ex.translation = translation
    ex.cue_pos, ex.span_pos, ex.article_pos, ex.realized_gender = None, [], None, None
    ex.input_ids, ex.prompt_len = None, 0
    ex.status = "ok"

    if ex.gold not in CUE_WORDS:
        ex.status = "neutral"
    elif not translation:
        ex.status = "empty_translation"
    elif len(ex.entity.split()) > 1:
        ex.status = "multiword_entity"
    if ex.status != "ok":
        return ex

    prompt = make_prompt(tokenizer, ex.source, src, tgt, use_chat)
    # The model continued directly after the prompt; base-model prompts end in ":" and the model
    # generated a leading space, chat prompts end in a newline.
    sep = "" if prompt[-1:].isspace() else " "
    ex.context = prompt + sep + translation
    trans_start = len(prompt) + len(sep)

    enc = tokenizer(ex.context, add_special_tokens=not use_chat, return_offsets_mapping=True)
    ex.input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    # prompt tokens end at or before the prompt text (a translation token may start at the space)
    ex.prompt_len = sum(1 for a, b in offsets if b <= len(prompt))

    # cue: first token of the first matching pronoun in the source sentence
    s_name = LANG_NAMES[src]
    src_start = ex.context.find(f"{s_name}: {ex.source}")
    if src_start < 0:
        ex.status = "source_not_found"
        return ex
    src_start += len(s_name) + 2
    cue_span = None
    for cue in CUE_WORDS[ex.gold]:
        m = re.search(rf"\b{cue}\b", ex.source, flags=re.IGNORECASE)
        if m:
            cue_span = (src_start + m.start(), src_start + m.end())
            break
    if cue_span is None:
        ex.status = "no_cue"
        return ex
    cue_toks = _tokens_overlapping(offsets, *cue_span)
    if not cue_toks:
        ex.status = "no_cue"
        return ex
    ex.cue_pos = cue_toks[0]

    # entity: source word index -> aligned target words (+ preceding article)
    src_words = ex.source.split()
    ent_idx = int(row[1])
    if not (0 <= ent_idx < len(src_words)) or src_words[ent_idx].lower().strip(",.") != ex.entity.lower():
        ent_idx = next((i for i, w in enumerate(src_words) if w.lower().strip(",.") == ex.entity.lower()), None)
    tgt_idx = sorted({t for s, t in alignment if s == ent_idx}) if ent_idx is not None else []
    tgt_words = _word_spans(translation)
    tgt_idx = [t for t in tgt_idx if t < len(tgt_words)]
    if not tgt_idx:
        ex.status = "no_alignment"
        return ex

    arts = SPAN_ARTICLES.get(tgt, set())
    char_spans = []
    for t in tgt_idx:
        a, b = tgt_words[t]
        word = translation[a:b].rstrip(".,;:!?\"'")
        b = a + len(word)
        if b <= a:
            continue
        char_spans.append((a, b))
        if t > 0:
            pa, pb = tgt_words[t - 1]
            if translation[pa:pb].lower() in arts:
                char_spans.append((pa, pb))
    pos = set()
    for a, b in char_spans:
        pos.update(_tokens_overlapping(offsets, trans_start + a, trans_start + b, min_pos=ex.prompt_len))
    ex.span_pos = sorted(pos)
    if not ex.span_pos:
        ex.status = "no_alignment"
        return ex

    # opening article: the first aligned word itself (e.g. "Lo" aligned to "developer") or the word
    # right before it, if it is an article/contraction
    broad = arts | {f for g in GENDER_ARTICLES.get(tgt, {}).values() for f in g}
    t0 = tgt_idx[0]
    for t in (t0, t0 - 1):
        if t >= 0 and translation[slice(*tgt_words[t])].lower() in broad:
            a, b = tgt_words[t]
            toks = _tokens_overlapping(offsets, trans_start + a, trans_start + b, min_pos=ex.prompt_len)
            if toks:
                ex.article_pos = toks[0]
            break
    if article_ids is not None and ex.article_pos is not None:
        tok = ex.input_ids[ex.article_pos]
        ex.realized_gender = next((g for g, ids in article_ids.items() if tok in ids), None)
    return ex


def gender_article_ids(tokenizer, lang, table=None):
    """{"male": set(ids), "female": set(ids)} of single-token article variants
    (lower/capitalised, with/without leading space or newline). table defaults to GENDER_ARTICLES."""
    table = GENDER_ARTICLES if table is None else table
    if lang not in table:
        raise ValueError(f"no gendered article list for '{lang}' (supported: {sorted(table)})")
    out = {}
    vocab = tokenizer.get_vocab()
    for g, forms in table[lang].items():
        ids = set()
        for form in forms:
            for v in {form, form.capitalize()}:
                # bare / word-initial vocabulary entries (SentencePiece "▁", byte-BPE "Ġ"); e.g. the
                # sentence-initial "Il" right after a chat template newline has no "▁"
                for cand in (v, "▁" + v, "Ġ" + v):
                    if cand in vocab:
                        ids.add(vocab[cand])
                for text in (" " + v, "\n" + v, v):
                    toks = tokenizer.tokenize(text)
                    if len(toks) == 1:
                        ids.add(tokenizer.convert_tokens_to_ids(toks[0]))
                    elif len(toks) == 2 and toks[0] in ("▁", "Ċ", "<0x0A>"):
                        ids.add(tokenizer.convert_tokens_to_ids(toks[1]))
        out[g] = ids
    overlap = out["male"] & out["female"]
    out["male"] -= overlap
    out["female"] -= overlap
    return out
