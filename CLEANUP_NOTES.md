# Cleanup notes (2026-07-06)

Nothing was deleted. Obsolete material was moved to `_archive/` (git-ignored):

| Moved to `_archive/` | Why |
|---|---|
| `old/` (distance_computation.py, functions.py, plots.ipynb, scratch*.ipynb) | Early exploratory code, superseded by `utils/` + `simulation suit 2/` |
| `equivalence_parallel.py` | Older parallel variant of `equivalence.py` |
| `performance_eval.py` | Early s-optimization runtime eval; superseded by `run_equivalence_cluster.py` (Table 5) and `exp6_runtime_scaling.py` |
| `results/` (dated runs 3.10.2026, 3.11.2026, 3.16.2026-mmd) | Outputs excluded from the push; reproducible from code |

Kept at top level (the main implementations): `run_equivalence_cluster.py`, `run_mmd_dotmark.py`, `equivalence.py`, `evaluate_all_metrics.py`, `generate_table.py`, `utils/`, `simulation suit 2/`.

New files: `README.md`, `.gitignore`, `requirements.txt` (was empty), this file.

## Before your first commit

The git index currently has stale entries staged (`.idea/*`, deleted `functions.py`). Run from the repo root:

```bash
git rm -r --cached .idea          # untrack IDE files (now git-ignored)
git rm --cached functions.py      # was staged, file now lives in _archive/old/
git add -A
git status                        # should show only code, README, .gitignore, requirements.txt
git commit -m "Clean initial import: Toscani-Fourier experiments"
```

Notes:
- `results_suite/` and the montage PNGs sit in the parent folder (`git/simulation/`), outside this repository root, so they will not be pushed either way.
- Duplication: `simulation suit 2/utils/` is a suite-local copy of `utils/` (plus `utils_ext/`). Both are kept so imports keep working in both entry points; consider consolidating into a single package later.
- Folder name `simulation suit 2` (sic) was left unchanged to avoid breaking Slurm scripts and paths; rename to `simulation_suite` in a follow-up commit if you like (update `sbatch_array.sh` accordingly).
