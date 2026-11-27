#!/bin/bash
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --job-name=gender-heads-cpu
#SBATCH -t 0-04:00
#SBATCH -o slurm.%N.%j.out
#SBATCH -e slurm.%N.%j.err
# Add your cluster's partition if needed, e.g. #SBATCH -p CPU

# CPU wrapper for the steps that need no GPU (WinoMT, Prior Bias). Runs any command from the
# repository root in conda env CONDA_ENV (default "gender-heads"):
#   sbatch --export=ALL,CONDA_ENV=winomt scripts/run_cpu.sbatch python winomt.py --trans_dir ...
#   sbatch --export=ALL,CONDA_ENV=winomt scripts/run_cpu.sbatch python prior_bias.py --trans_dir ...

eval "$("${CONDA_EXE:-conda}" shell.bash hook)"
conda activate "${CONDA_ENV:-gender-heads}"

cd "$SLURM_SUBMIT_DIR"
SECONDS=0
"$@"
status=$?
echo "Job finished in $((SECONDS / 60)) min $((SECONDS % 60)) s (exit $status)."
exit $status
