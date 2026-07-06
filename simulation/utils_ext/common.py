import os, json, csv
from pathlib import Path

def set_thread_safety_defaults():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def write_json(path, obj):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def write_csv(path, rows):
    path = Path(path)
    ensure_dir(path.parent)
    if not rows:
        return
    header = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

def merge_csvs(csv_paths, out_path):
    import csv
    rows=[]
    for p in csv_paths:
        p = Path(p)
        if not p.exists():
            continue
        with open(p, "r", newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            rows.extend(list(rdr))
    write_csv(out_path, rows)
