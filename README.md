# From Gender Priors to Contextual Disambiguation in MT: code

Code for *From Gender Priors to Contextual Disambiguation in MT: Causal Evidence of Gender Encoding in Attention Heads*.

The pipeline translates the curated WinoMT minimal pairs with decoder-only LLMs, measures Minimal Pair Accuracy (MPA) and Prior Bias, ranks attention heads by how much they attend to the gender cue (*he/she*), and ablates the top-ranked heads to test whether they cause the gender of the translated article.

## Files

```
data/en_pro.txt, data/en_anti.txt   curated WinoMT minimal pairs (1582); line i of both files is one pair
data/en_neu.txt                     neutral set (1582): line i of en_pro with they/them/their as the only cue
common.py                           prompt, model loading, fast_align, token positions (shared)
translate_hf.py                     1. translation
winomt.py                           2. WinoMT gender evaluation + MPA
prior_bias.py                       2b. Prior Bias on the neutral set (% masculine / feminine)
attention.py                        3. per-head cue attention, rankings, heatmaps
ablate.py                           4. top-k / random-k head ablation, flip rates, plots
```

## Setup

The model scripts (`translate_hf.py`, `attention.py`, `ablate.py`) and the evaluation scripts (`winomt.py`, `prior_bias.py`, which use spaCy) were run in two separate environments; the results in the paper were produced this way:

```bash
conda create -n gender-heads python=3.12 && conda activate gender-heads
pip install -r requirements.txt

conda create -n winomt python=3.11 && conda activate winomt
pip install -r requirements-winomt.txt
for l in it es fr de; do python -m spacy download ${l}_core_news_sm; done
```

[fast_align](https://github.com/clab/fast_align) is needed for word alignment. The default path is `~/fast_align/build/fast_align`; change it with `--fast_align`. Alignments are forward only (`-d -o -v`), as in WinoMT.

```bash
git clone https://github.com/clab/fast_align ~/fast_align
cd ~/fast_align && mkdir build && cd build && cmake .. && make
```

Llama-2 and Gemma-2 are gated on Hugging Face: accept their licenses and log in (`huggingface-cli login`) or set `HF_TOKEN` (the Slurm wrappers source `~/.hf_token.sh` if it exists).

## Models

| role      | Llama-2 family                  | Gemma-2 family                                            |
|-----------|---------------------------------|-----------------------------------------------------------|
| base      | `meta-llama/Llama-2-7b-hf`      | `google/gemma-2-9b`                                       |
| MT-tuned  | `Unbabel/TowerInstruct-7B-v0.2` | `ModelSpace/GemmaX2-28-9B-v0.1`, `Unbabel/Tower-Plus-9B`  |

Every model is loaded in the dtype of its checkpoint (`--dtype auto`) and run with batch size 1, so a sentence's output never depends on the other sentences in the batch. Outputs go to `<stage>/<tag>/<lang>/`, where `<tag>` is the basename of the Hugging Face id. Ablation is run on the MT-tuned models only.

## Running step by step

The commands below use TowerInstruct; replace `--model` for the other models. With Slurm, prefix any Python command with `sbatch scripts/run.sbatch` (for example `sbatch scripts/run.sbatch translate_hf.py --model ...`).

**1. Translate** (GPU). Greedy decoding with the prompt `Translate the following text from English into <Lang>.\nEnglish: <src>\n<Lang>:`, wrapped in the chat template when the tokenizer has one. Writes `translations/<tag>/en_{pro,anti}_<lang>.txt` (`source ||| translation`).

```bash
python translate_hf.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it es fr de
```

**2. WinoMT and MPA** (CPU, env `winomt`). The gender of the translated entity comes from spaCy morphology of the target words aligned to it. Writes `summary_<lang>.tsv` (pro_acc, anti_acc, mpa, pro_f, pro_m), `minimal_pairs_<lang>.json` (pairs correct on both sides) and `en_{pro,anti}_<lang>.json` (correct lines).

```bash
python winomt.py --trans_dir translations/TowerInstruct-7B-v0.2 --out_dir winomt/TowerInstruct-7B-v0.2 \
    --tgt_lang it es fr de --inputs data/en_pro.txt data/en_anti.txt
```

**2b. Prior Bias** (translate `data/en_neu.txt` in step 1 with `--inputs data/en_neu.txt`, then CPU, env `winomt`). The neutral set has no gender cue, so there is no correct answer: the script predicts the gender of each translated entity as in step 2 and reports the % masculine and feminine (out of entities with a masculine or feminine prediction; the % without gender is reported separately), overall and by the stereotypical gender of the entity. Writes `prior_bias_<lang>.tsv` and per-line predictions `en_neu_<lang>_genders.tsv`.

```bash
python prior_bias.py --trans_dir translations/TowerInstruct-7B-v0.2 --out_dir winomt/TowerInstruct-7B-v0.2 \
    --tgt_lang it es fr de
```

**3. Cue attention and head ranking** (GPU). For each sentence and head: the mean, over the positions that predict the translated entity (and its article), of the attention to the first token of the source pronoun. Heads are ranked by the mean over the minimal pairs that are correct on both sides, separately for feminine and masculine sentences. Writes `ranking_{female,male}.json`, per-sentence scores (`en_{pro,anti}_scores.npz`) and heatmaps.

```bash
python attention.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it es fr de --winomt_dir winomt
```

**4. Ablation** (GPU; Italian, Spanish, French). Zeroes the output of the top-k heads of the sentence's own gender ranking (and, as a control, k random heads), for k = 0..20. The input is cut just before the article that opens the entity, and the probabilities of the masculine and feminine articles are read at that position (it: il/lo/uno vs la/una; es: el/un vs la/una; fr: le/un vs la/une). Only pairs that are correct on both sides, whose two articles can be scored, and whose full model already prefers the correct article on both sides are kept. Writes `results.tsv` (per sentence), `summary.tsv` (means with 95% bootstrap CIs), `flip_rate.tsv` (flip rates with Wilson 95% CIs), `flip_counts.tsv` and `ablation_max.png`. Flip rates are also split by input file (en_pro = pro-stereotypical, en_anti = anti-stereotypical sentences) in `flip_rate_by_input.tsv`.

```bash
python ablate.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it es fr --max_k 20 --winomt_dir winomt
```

Re-plotting or changing the summary filter needs no GPU: add `--summary_only` (and `--metric max|avg|sum`, `--filter both_correct|correct|incorrect|all`). `correct` keeps every correct, baseline-positive sentence without pairing; `incorrect` (exploratory, not in the paper) keeps sentences whose translated gender is wrong and whose model prefers the wrong article at k=0; outputs of filters other than `both_correct` get the suffix `_<filter>`.

