# Toscani–Fourier Distance: Numerical Experiments

Code accompanying *"Toscani-Fourier Distance on Probability Measures: Wasserstein Control, Topological Equivalence on Model Classes, and Duality"* (Mohammadi, 2026): [arXiv:2609.23163](https://arxiv.org/abs/2609.23163).

The Toscani–Fourier distance is estimated two ways, matching the paper:

- **Monte Carlo estimator** (`simulation suit 2/utils_ext/toscani_mc.py`) — importance sampling of frequencies on an annulus `{r_min <= ||u|| <= r_max}` with density proportional to `||u||^{-ps}` and analytic normalizing constant `Z` (Section 6.1 of the paper). Used by all synthetic experiments.
- **FFT estimator** (`utils/metrics.py`, `toscani_metric`) — 2-D DFT of normalized images on the pixel grid, weight `max(||u||, 2π/max(H,W))^{-ps}`, DC term removed. Used by the DOTmark experiments. Note: pixel-index coordinates (not [0,1]^2), so raw values differ from the unit-square convention by the dilation factor `H^{s-d/p}`; all reported comparisons (Spearman, triplet accuracy, ROC, N-RMSE after affine calibration) are invariant to this monotone rescaling per resolution.

## Interactive visualization

`visualization/fourier-embedding.html` is a self-contained interactive essay (open in any browser, no dependencies): Part I builds the classical theory of the characteristic-function embedding visually; Part II runs the paper's main results live — the finiteness window `d/p < s < 1+d/p` (Props. 6/9), Wasserstein control and the scaling obstruction (Thm. 22, Lemma 23), and the `p = 2` energy-kernel MMD identity (Lemma 39, Cor. 40). See `visualization/README.md`.

## Layout

```
simulation suit 2/          Synthetic experiment suite (Slurm-ready)
  experiments/exp1_finiteness.py             cutoff/truncation sensitivity  -> paper Fig. exp1
  experiments/exp2_scaling.py                dilation homogeneity T ~ λ^{s-d/p} (Lemma: scaling)
  experiments/exp3_global_control.py         T vs max{W^{s-d/p}, W} translation family -> paper Table/Fig. exp3
  experiments/exp4_scale_control_equivalence.py  contamination sequences on bounded support
  experiments/exp5_p2_mmd_identity.py        p=2 identity T^2 = c(d,H)·MMD^2 (energy kernel) -> paper Table exp5
  experiments/exp6_runtime_scaling.py        runtime vs n and M
  experiments/exp7_dotmark.py                DOTmark pipeline (suite version)
  utils/, utils_ext/                          suite-local helpers (self-contained copy)
  make_tasks.py / run_suite_task.py / assemble_results.py / sbatch_array.sh

utils/                      Shared helpers for the top-level DOTmark scripts
run_equivalence_cluster.py  DOTmark pairwise study: N-RMSE, Spearman, triplet acc, runtimes -> paper Tables 4-5
run_mmd_dotmark.py          Gaussian-kernel MMD two-sample tests on DOTmark -> paper Tables 6-8 + appendix
equivalence.py              DOTmark scatter/ROC figures at s=1.482 (p=2), s=0.693 (p=5) -> paper Figs. scatter/ROC
evaluate_all_metrics.py     Full pairwise evaluation incl. distance matrices and clustering diagnostics
generate_table.py           LaTeX long-table generation from run_mmd_dotmark.py output
```

## Data

DOTmark 1.0 (Schrieber, Schuhmacher, Gottschlich, 2017) is expected under `data/Data/<ClassName>/*.csv` at resolutions 32/64/128/256. It is not tracked in this repository; download it from the authors' site and place it accordingly. Classes used in the paper: LogGRF, LogitGRF, GRFrough, GRFmoderate, GRFsmooth, Shapes, MicroscopyImages, ClassicImages (CauchyDensity and WhiteNoise excluded).

## Reproducing the paper

Synthetic suite (local):

```bash
cd "simulation suit 2"
python make_tasks.py --out tasks.jsonl
python run_suite_task.py --tasks tasks.jsonl --task_index 0 --out_root results_suite
python assemble_results.py --out_root results_suite
```

On Slurm: edit `sbatch_array.sh` (account/partition, `--array=1-N` with `N = lines(tasks.jsonl)`) and `sbatch sbatch_array.sh`.

DOTmark (from repository root, with `data/Data` in place):

```bash
python run_equivalence_cluster.py     # Tables 4-5
python run_mmd_dotmark.py             # Tables 6-8, appendix tables
python generate_table.py              # LaTeX tables from MMD results
python equivalence.py                 # scatter/ROC figures
```

## Environment

```bash
pip install -r requirements.txt
```

Older exploratory code (superseded scripts, scratch notebooks, dated result sets) lives in `_archive/`, which is git-ignored.
