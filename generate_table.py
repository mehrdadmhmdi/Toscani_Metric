import pandas as pd
import numpy as np
from pathlib import Path

INPUT_CSV = "results_mmd/mmd_results_full.csv"
OUT_DIR = Path("tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
PVAL = 5
S_LIST = [0.41, 0.74, 1.06, 1.39]

df = pd.read_csv(INPUT_CSV)

# keep only p=5, res=256
df = df[(df["res"] == RES) & (df["p"] == PVAL)].copy()

# pair label
df["pair"] = df["class_1"] + " vs " + df["class_2"]

# normalize s
df["s_str"] = df["s"].astype(str).replace({"nan": "", "": ""})

def method_label(row):
    if row["metric"] == "sliced_wasserstein":
        return "SW"
    return f"T_{{{float(row['s']):.2f}}}"

df["method_label"] = df.apply(method_label, axis=1)

method_order = ["SW"] + [f"T_{{{s:.2f}}}" for s in S_LIST]

# sort pairs alphabetically
pair_order = sorted(df["pair"].unique())

def fmt_pval(x):
    x = float(x)
    if x < 1e-3:
        return f"{x:.2e}"
    return f"{x:.3f}"

def fmt_mmd(x):
    return f"{float(x):.3f}"

def fmt_sigma(x):
    return f"{float(x):.3g}"

def make_results_cell(row):
    return f"{fmt_mmd(row['mmd_u'])} / {fmt_pval(row['pvalue'])} / {int(row['reject_alpha'])}"

def make_sigma_cell(row):
    return fmt_sigma(row["bandwidth_sigma"])

# pivot for results
res_rows = []
sig_rows = []

for pair in pair_order:
    sub = df[df["pair"] == pair].copy()

    res_map = {m: "" for m in method_order}
    sig_map = {m: "" for m in method_order}

    for _, r in sub.iterrows():
        m = r["method_label"]
        res_map[m] = make_results_cell(r)
        sig_map[m] = make_sigma_cell(r)

    res_rows.append([pair] + [res_map[m] for m in method_order])
    sig_rows.append([pair] + [sig_map[m] for m in method_order])

def latex_longtable(
    rows,
    headers,
    caption,
    label,
    first_col_width="4.8cm",
    other_col_width="3.0cm"
):
    colspec = f">{{\\raggedright\\arraybackslash}}p{{{first_col_width}}}" + "".join(
        [f">{{\\centering\\arraybackslash}}p{{{other_col_width}}}" for _ in headers[1:]]
    )

    lines = []
    lines.append("\\scriptsize")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    lines.append(f"\\begin{{longtable}}{{{colspec}}}")
    lines.append(f"\\caption{{{caption}}}\\label{{{label}}}\\\\")
    lines.append("\\toprule")
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\endfirsthead")

    lines.append("\\toprule")
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\endhead")

    lines.append("\\midrule")
    lines.append(
        "\\multicolumn{%d}{r}{\\emph{Continued on next page}} \\\\" % len(headers)
    )
    lines.append("\\endfoot")

    lines.append("\\bottomrule")
    lines.append("\\endlastfoot")

    for row in rows:
        safe = [str(x).replace("_", "\\_") for x in row]
        lines.append(" & ".join(safe) + " \\\\")

    lines.append("\\end{longtable}")
    return "\n".join(lines)

headers = [
    "Class pair",
    "SW",
    "T_{0.41}",
    "T_{0.74}",
    "T_{1.06}",
    "T_{1.39}",
]

caption_results = (
    "Gaussian-kernel MMD two-sample tests on DOTmark at resolution "
    "$256\\times256$ with $p=5$. Each cell reports "
    "$\\widehat{\\mathrm{MMD}}_u^2$ / permutation $p$-value / rejection "
    "indicator at level $\\alpha=0.05$. All tests use $n_1=n_2=10$ images "
    "and $2000$ permutations."
)

caption_sigma = (
    "Gaussian-kernel bandwidths selected by the median heuristic for the "
    "DOTmark MMD tests at resolution $256\\times256$ with $p=5$."
)

tex_results = latex_longtable(
    res_rows,
    headers,
    caption_results,
    "tab:appendix_mmd_p5_res256_results",
    first_col_width="5.2cm",
    other_col_width="3.1cm",
)

tex_sigma = latex_longtable(
    sig_rows,
    headers,
    caption_sigma,
    "tab:appendix_mmd_p5_res256_bandwidths",
    first_col_width="5.2cm",
    other_col_width="2.4cm",
)

(OUT_DIR / "appendix_mmd_p5_res256_results.tex").write_text(tex_results)
(OUT_DIR / "appendix_mmd_p5_res256_bandwidths.tex").write_text(tex_sigma)

print("Wrote:")
print(OUT_DIR / "appendix_mmd_p5_res256_results.tex")
print(OUT_DIR / "appendix_mmd_p5_res256_bandwidths.tex")