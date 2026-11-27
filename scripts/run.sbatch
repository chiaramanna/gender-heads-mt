#!/bin/bash
#SBATCH -N 1
#SBATCH --job-name=gender-heads
#SBATCH -t 0-24:00
#SBATCH -o slurm.%N.%j.out
#SBATCH -e slurm.%N.%j.err
#SBATCH --gres=gpu:1
# Add your cluster's partition if needed, e.g. #SBATCH -p GPU

# Generic wrapper, run from the repository root:
#   sbatch scripts/run.sbatch translate_hf.py --model Unbabel/TowerInstruct-7B-v0.2 --tgt_lang it es fr de
# Chain stages:
#   a=$(sbatch --parsable scripts/run.sbatch attention.py ...); sbatch --dependency=afterok:$a scripts/run.sbatch ablate.py ...
#
# Conda env: CONDA_ENV (default "gender-heads"), e.g. sbatch --export=ALL,CONDA_ENV=winomt ...
# Gated models: put `export HF_TOKEN=hf_...` in ~/.hf_token.sh (chmod 600).

eval "$("${CONDA_EXE:-conda}" shell.bash hook)"
conda activate "${CONDA_ENV:-gender-heads}"
[ -f ~/.hf_token.sh ] && source ~/.hf_token.sh

cd "$SLURM_SUBMIT_DIR"
SECONDS=0
python "$@"
status=$?
echo "Job finished in $((SECONDS / 60)) min $((SECONDS % 60)) s (exit $status)."
exit $status
