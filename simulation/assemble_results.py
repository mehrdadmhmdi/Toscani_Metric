#!/usr/bin/env python3
import json, csv, argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="results_suite")
    ap.add_argument("--out", default="results_suite/_assembled")
    args = ap.parse_args()

    root = Path(args.out_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # merge metrics.csv
    rows=[]
    for p in root.rglob("metrics.csv"):
        try:
            with open(p, "r", newline="", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    row["_path"] = str(p)
                    rows.append(row)
        except Exception:
            pass
    if rows:
        with open(out/"metrics_all.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # summaries
    with open(out/"summaries_all.jsonl", "w", encoding="utf-8") as f:
        for p in root.rglob("summary.json"):
            try:
                with open(p, "r", encoding="utf-8") as g:
                    obj = json.load(g)
                obj["_path"] = str(p)
                f.write(json.dumps(obj) + "\n")
            except Exception:
                pass

    print(f"Assembled outputs -> {out}")

if __name__ == "__main__":
    main()
