# Toscani–Fourier numerics suite (Slurm-ready)

This is a **theory-aligned** numerical implementation for the must-do structure:

- exp1: finiteness / cutoff sensitivity (MC CF estimator)
- exp2: dilation scaling (shows obstruction + correct homogeneity)
- exp3: global one-way control (log-log + ratio)
- exp4: reverse/equivalence behavior on bounded support (convergence sequence)
- exp5: p=2 identity check vs energy/MMD^2 (up to constant)
- exp6: runtime scaling in n and M
- exp7: DOTmark (optional; uses your FFT + POT sliced-W utilities)

## Local
```bash
python make_tasks.py --out tasks.jsonl
python run_suite_task.py --tasks tasks.jsonl --task_index 0 --out_root results_suite
python assemble_results.py --out_root results_suite
```

## Slurm array
1) Edit `sbatch_array.sh` (account/partition/time).
2) Set `#SBATCH --array=1-N` where `N = lines(tasks.jsonl)`.
3) `sbatch sbatch_array.sh`

Outputs go to `results_suite/<exp>/<name>/`.
