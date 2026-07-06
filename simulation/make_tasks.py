#!/usr/bin/env python3
import json, argparse
from pathlib import Path
import numpy as np

DEFAULT = {
  "experiments": [
      # {"exp": "exp1_finiteness", "grid": [
      #     {"name": "d16_p2_rmax80-2",
      #      "d": 16, "p": 2, "n": 20000, "M": 8192, "seed": 0,
      #      "s_targets": [7.5, 8.25, 8.6, 9.7],
      #      "r_min_fixed": 1e-3,
      #      "r_max_grid": [1, 10, 30, 80, 200, 500, 1000, 4000],
      #      "r_max_fixed": 80.0,
      #      "r_min_grid": [0.00001, 0.0001, 0.001, 0.01, 0.1]},
      #
      #     {"name": "d16_p2_rmax70-2",
      #      "d": 16, "p": 2, "n": 20000, "M": 8192, "seed": 0,
      #      "s_targets": [7.5, 8.25, 8.6, 9.7],
      #      "r_min_fixed": 1e-3,
      #      "r_max_grid": [1, 10, 30, 80, 200, 500, 1000, 4000],
      #      "r_max_fixed": 60.0,
      #      "r_min_grid": [0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5]},
      #
      #     {"name": "d2_p2_rmax80-2",
      #      "d": 2, "p": 2, "n": 20000, "M": 8192, "seed": 0,
      #      "s_targets": [0.3, 1.4, 1.7, 3.5],
      #      "r_min_fixed": 1e-3,
      #      "r_max_grid": [1, 10, 30, 80, 200, 500, 1000, 4000],
      #      "r_max_fixed": 80.0,
      #      "r_min_grid": [0.00001, 0.0001, 0.001, 0.01, 0.1]},
      #
      #     {"name": "d2_p5_rmax80-2",
      #      "d": 2, "p": 5, "n": 20000, "M": 8192, "seed": 0,
      #      "s_targets": [0.1, 0.7, 1.1, 2.3],
      #      "r_min_fixed": 1e-3,
      #      "r_max_grid": [1, 10, 30, 80, 200, 500, 1000, 4000],
      #      "r_max_fixed": 80.0,
      #      "r_min_grid": [0.00001, 0.0001, 0.001, 0.01, 0.1]},
      # ]}
      # {"exp": "exp2_scaling", "grid": [
      #     {"name": "d2_p2_s16", "d": 2, "p": 2, "s": 1.6, "n": 20000, "M": 1024, "n_proj": 2048, "seed": 1},
      #     {"name": "d2_p5_s11", "d": 2, "p": 5, "s": 1.1, "n": 20000, "M": 1024, "n_proj": 2048, "seed": 1}
      # ]},
      # {"exp": "exp3_global_control", "grid": [
      #     {"name": "d2_p2_s16_a06",
      #      "d": 2, "p": 2, "s": 1.6, "alpha": 0.6,
      #      "K": 300, "n": 30000, "M": 8192, "n_proj": 8192,
      #      "r_min": 1e-3, "r_max": 8.0,
      #      "shift_min": 0.02, "shift_max": 3.00,
      #      "scale_min": 1.00, "scale_max": 1.00,
      #      "seed": 2, "base_seed": 2002},
      #
      #     {"name": "d2_p5_s10_a06",
      #      "d": 2, "p": 5, "s": 1.0, "alpha": 0.6,
      #      "K": 300, "n": 30000, "M": 8192, "n_proj": 8192,
      #      "r_min": 1e-3, "r_max": 6.0,
      #      "shift_min": 0.02, "shift_max": 3.00,
      #      "scale_min": 1.00, "scale_max": 1.00,
      #      "seed": 2, "base_seed": 2005},
      #
      #     {"name": "d16_p2_s86_a06",
      #      "d": 16, "p": 2, "s": 8.6, "alpha": 0.6,
      #      "K": 250, "n": 50000, "M": 16384, "n_proj": 16384,
      #      "r_min": 5e-4, "r_max": 8.0,
      #      "shift_min": 0.02, "shift_max": 3.00,
      #      "scale_min": 1.00, "scale_max": 1.00,
      #      "seed": 2, "base_seed": 2162},
      #
      #     {"name": "d16_p5_s38_a06",
      #      "d": 16, "p": 5, "s": 3.8, "alpha": 0.6,
      #      "K": 250, "n": 50000, "M": 32768, "n_proj": 16384,
      #      "r_min": 5e-4, "r_max": 6.0,
      #      "shift_min": 0.02, "shift_max": 3.00,
      #      "scale_min": 1.00, "scale_max": 1.00,
      #      "seed": 2, "base_seed": 2165}
      # ]},
      # {"exp": "exp4_scale_control_equivalence", "grid": [
      #     {"name": "d2_p2_s16_a06", "d": 2, "p": 2, "s": 1.6, "alpha": 0.6,
      #      "n": 30000, "M": 8192, "n_proj": 8192, "n_reps": 50,
      #      "r_min": 1e-3, "r_max": 8.0,
      #      "eps_list": list(np.geomspace(0.3, 1e-3, 32)), "seed": 2},
      #
      #     {"name": "d2_p5_s10_a06", "d": 2, "p": 5, "s": 1.0, "alpha": 0.6,
      #      "n": 30000, "M": 8192, "n_proj": 8192, "n_reps": 50,
      #      "r_min": 1e-3, "r_max": 6.0,
      #      "eps_list": list(np.geomspace(0.3, 1e-3, 32)), "seed": 2},
      #
      #     {"name": "d16_p2_s86_a06", "d": 16, "p": 2, "s": 8.6, "alpha": 0.6,
      #      "n": 50000, "M": 16384, "n_proj": 16384, "n_reps": 50,
      #      "r_min": 5e-4, "r_max": 8.0,
      #      "eps_list": list(np.geomspace(0.2, 1e-3, 28)), "seed": 2},
      #
      #     {"name": "d16_p5_s38_a06", "d": 16, "p": 5, "s": 3.8, "alpha": 0.6,
      #      "n": 50000, "M": 32768, "n_proj": 16384, "n_reps": 50,
      #      "r_min": 5e-4, "r_max": 6.0,
      #      "eps_list": list(np.geomspace(0.15, 1e-3, 24)), "seed": 2}
      # ]},
      {"exp": "exp5_p2_mmd_identity", "grid": [
          # {"name": "mmd_d2_s16_a12",
          #  "d": 2, "s": 1.6, "alpha": 1.2,
          #  "K": 300, "n": 30000, "M": 8192,
          #  "r_min": 1e-3, "r_max": 8.0,
          #  "seed": 2},

          {"name": "mmd_d16_s86_a12",
           "d": 16, "s": 8.6, "alpha": 1.2,
           "K": 250, "n": 30000, "M": 16384,
           "r_min": 5e-4, "r_max": 8.0,
           "seed": 2}
      ]}
  ]
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Optional JSON config; if omitted uses built-in default.")
    ap.add_argument("--out", default="tasks.jsonl", help="Output JSONL task list.")
    args = ap.parse_args()

    cfg = DEFAULT
    if args.config is not None:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    tasks=[]
    for block in cfg["experiments"]:
        for t in block["grid"]:
            tt = dict(t)
            tt["exp"] = block["exp"]
            tasks.append(tt)

    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    print(f"Wrote {len(tasks)} tasks -> {out}")

if __name__ == "__main__":
    main()
