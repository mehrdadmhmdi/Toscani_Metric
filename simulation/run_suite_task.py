#!/usr/bin/env python3
import os, json, argparse
from pathlib import Path

from utils_ext.common import set_thread_safety_defaults, ensure_dir, write_json

EXP_MODULES = {
    "exp1_finiteness": "experiments.exp1_finiteness",
    "exp2_scaling": "experiments.exp2_scaling",
    "exp3_global_control": "experiments.exp3_global_control",
    "exp4_scale_control_equivalence": "experiments.exp4_scale_control_equivalence",
    "exp5_p2_mmd_identity": "experiments.exp5_p2_mmd_identity",
    "exp6_runtime_scaling": "experiments.exp6_runtime_scaling",
    "exp7_dotmark": "experiments.exp7_dotmark",
}

def load_tasks(tasks_path: str):
    tasks=[]
    with open(tasks_path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith("#"):
                continue
            tasks.append(json.loads(line))
    return tasks

def main():
    set_thread_safety_defaults()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="tasks.jsonl")
    ap.add_argument("--out_root", default="results_suite")
    ap.add_argument("--task_index", type=int, default=None, help="0-based; default uses SLURM_ARRAY_TASK_ID-1")
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if not tasks:
        raise RuntimeError("No tasks found in tasks.jsonl")

    if args.task_index is None:
        slurm_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        if slurm_id is None:
            raise RuntimeError("Provide --task_index or run under Slurm array.")
        idx = int(slurm_id) - 1
    else:
        idx = int(args.task_index)

    if idx < 0 or idx >= len(tasks):
        raise IndexError(f"task_index {idx} out of range [0,{len(tasks)-1}]")

    task = tasks[idx]
    exp = task["exp"]
    name = task.get("name", f"task_{idx:04d}")

    out_dir = Path(args.out_root) / exp / name
    ensure_dir(out_dir)

    write_json(out_dir/"_meta.json", {"task_index": idx, "exp": exp, "name": name})

    modname = EXP_MODULES.get(exp)
    if modname is None:
        raise KeyError(f"Unknown exp {exp}. Known: {list(EXP_MODULES)}")
    mod = __import__(modname, fromlist=["run"])
    mod.run(str(out_dir), task)
    print(f"✅ finished {exp} :: {name} -> {out_dir}")

if __name__ == "__main__":
    main()
