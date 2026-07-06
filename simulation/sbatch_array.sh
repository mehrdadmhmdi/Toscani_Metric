#!/bin/bash
#SBATCH --job-name=toscani_suite
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --array=1-9
#SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=you@illinois.edu

set -euo pipefail

module purge
# module load python/3.11
# source ~/venvs/toscani/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}

python make_tasks.py --out tasks.jsonl
echo "Tasks: $(wc -l < tasks.jsonl)"

python run_suite_task.py --tasks tasks.jsonl --out_root results_suite
