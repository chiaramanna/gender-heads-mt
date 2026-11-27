#!/bin/bash
# Submit the whole pipeline to Slurm as a chain of dependent jobs. Run from the repository root:
#   bash scripts/run_all.sh                         # all five models
#   MODELS="Unbabel/TowerInstruct-7B-v0.2" bash scripts/run_all.sh
#   DRY_RUN=1 bash scripts/run_all.sh               # print the sbatch commands, submit nothing
#   NEUTRAL=0 bash scripts/run_all.sh               # skip the neutral set (translation + prior_bias.py)
#   SBATCH_ARGS="-p GPU --exclude=node1" bash scripts/run_all.sh   # extra options for every job
#   ENV=myenv WINOMT_ENV=myspacy bash scripts/run_all.sh  # conda env names (default gender-heads, winomt)
#
# Per model (GPU = scripts/run.sbatch, env gender-heads; CPU = scripts/run_cpu.sbatch):
#   translate pro+anti (GPU, it es fr de) -> winomt.py (CPU, env winomt) -> attention.py (GPU, it es fr de)
#     -> ablate.py (GPU, it es fr, k = 0..20; MT-tuned models only)
#   translate neutral set (GPU) -> prior_bias.py (CPU, env winomt)
# Outputs: translations/ winomt/ attention/ ablation/. Stages that already have their outputs skip
# the work, so re-running this script after a failure only redoes what is missing.

set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"meta-llama/Llama-2-7b-hf Unbabel/TowerInstruct-7B-v0.2 google/gemma-2-9b ModelSpace/GemmaX2-28-9B-v0.1 Unbabel/Tower-Plus-9B"}
BASE_MODELS="meta-llama/Llama-2-7b-hf google/gemma-2-9b"                   # no ablation for these
LANGS="it es fr de"
ABL_LANGS="it es fr"                                                      # German articles are case-ambiguous
SBATCH_ARGS=${SBATCH_ARGS:-}
ENV=${ENV:-gender-heads}                 # conda env for the models
WINOMT_ENV=${WINOMT_ENV:-winomt}         # conda env for winomt.py and prior_bias.py
NEUTRAL=${NEUTRAL:-1}                    # 0 = skip the neutral-set translation and prior_bias.py

submit() {   # submit <name> <dependency job ids, comma separated or empty> <env> <wrapper> <command...>
    local name=$1 dep=$2 env=$3 wrapper=$4; shift 4
    local opts="--parsable --job-name=$name --export=ALL,CONDA_ENV=$env $SBATCH_ARGS"
    [ -n "$dep" ] && opts="$opts --dependency=afterok:${dep//,/:}"
    if [ -n "${DRY_RUN:-}" ]; then
        echo "sbatch $opts $wrapper $*" >&2; echo "dry$RANDOM"
    else
        sbatch $opts "$wrapper" "$@"
    fi
}
GPU=scripts/run.sbatch
CPU=scripts/run_cpu.sbatch

for id in $MODELS; do
    tag=$(basename "$id")
    tr=$(submit "tr_$tag" "" $ENV $GPU translate_hf.py --model "$id" --tgt_lang $LANGS --resume)
    neu= pb=
    if [ "$NEUTRAL" != 0 ]; then
        neu=$(submit "neu_$tag" "" $ENV $GPU translate_hf.py --model "$id" --tgt_lang $LANGS --resume \
              --inputs data/en_neu.txt)
        pb=$(submit "pb_$tag" "$neu" $WINOMT_ENV $CPU python prior_bias.py --trans_dir "translations/$tag" \
             --out_dir "winomt/$tag" --tgt_lang $LANGS --input data/en_neu.txt)
    fi
    wmt=$(submit "wmt_$tag" "$tr" $WINOMT_ENV $CPU python winomt.py --trans_dir "translations/$tag" \
          --out_dir "winomt/$tag" --tgt_lang $LANGS --inputs data/en_pro.txt data/en_anti.txt)
    att=$(submit "att_$tag" "$wmt" $ENV $GPU attention.py --model "$id" --tgt_lang $LANGS --winomt_dir winomt)
    if [[ " $BASE_MODELS " != *" $id "* ]]; then
        abl=$(submit "abl_$tag" "$att" $ENV $GPU ablate.py --model "$id" --tgt_lang $ABL_LANGS \
              --max_k 20 --winomt_dir winomt)
    fi
    echo "$tag: translate $tr, ${neu:+neutral $neu, }winomt $wmt, ${pb:+prior bias $pb, }attention $att${abl:+, ablation $abl}"
    unset abl
done

