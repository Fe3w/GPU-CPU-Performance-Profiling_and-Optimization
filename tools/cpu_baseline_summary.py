#!/usr/bin/env python3
"""cpu_baseline_summary.py - tables for a scripts/run_cpu_baselines.sh run.

    python3 tools/cpu_baseline_summary.py <run folder>

Writes into the run folder:
  final_results.csv  same columns as docs/results/final_results.csv. stage is S1_O0, S1_O2,
                     S1_O3native, S2 or S3; variant holds the compiler flags; x_vs_s1 is
                     relative to the S1 build of the recorded results (-O0 for W01-W03,
                     -O2 for W04).
  BASELINES.md       time of every stage and its speedup over each S1 build.
Uses the CSV adapters of tools/final_summary.py. Standard library only.
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_summary as fs  # noqa: E402

KEY = re.compile(r"^(W0\d)_CPU_(S[123])(?:_(O0|O2|O3native))?(?:_N(\d+))?$")
TAGS = ("O0", "O2", "O3native")


def main():
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "runs.csv").is_file():
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    info = fs.info(run)
    groups = {}
    for r in fs.rows_of(run / "runs.csv"):
        w, s, tag, _ = KEY.match(r["key"]).groups()
        csv_path = run / "csv" / f"{r['key']}.csv"
        d = fs.parse(f"{w}_CPU_{s}", csv_path) if r["exit_code"] == "0" else None
        if d is None or d["correct"] != "YES":
            sys.exit(f"{r['key']}: no correct result (exit {r['exit_code']}); no summary written")
        d.update(stage=f"{s}_{tag}" if tag else s, threads=r["threads"], exit=r["exit_code"],
                 flags=fs.rows_of(csv_path)[-1]["compiler_flags"])
        groups.setdefault((w, int(d["n"])), []).append(d)

    with open(fs.REPO / "docs/results/final_results.csv", newline="") as fh:
        head = next(csv.reader(fh))
    rows = []
    md = [f"# CPU baselines at three optimization levels: run `{run.name}`", ""]
    if run.name.endswith("-smoke"):
        md += ["> **Smoke run** (tiny sizes, 1 iteration): not a measurement.", ""]
    md += [f"{info.get('cpu', '?')}; {info.get('compiler', '?')}; tree `{info.get('tree sha', '?')}`; "
           f"{info.get('protocol', '?')}; governor {info.get('governor', '?')}, no_turbo {info.get('no_turbo', '?')}.", "",
           "Times are ms per iteration, mean ± SD over the repetitions. S1 is the same single-thread source at each level. "
           "A dash means that level is not built for that workload.", "",
           "| Workload | N | Stage | Flags | Threads | ms | × vs S1 -O0 | × vs S1 -O2 | × vs S1 -O3 -march=native |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (w, n), ds in sorted(groups.items()):
        s1 = {t: next((d["mean"] for d in ds if d["stage"] == f"S1_{t}"), None) for t in TAGS}
        base = "O2" if w == "W04" else "O0"
        prev = {"S2": f"S1_{base}", "S3": "S2"}
        mean = {d["stage"]: d["mean"] for d in ds}
        for d in ds:
            p = prev.get(d["stage"], "")
            x = s1[base] / d["mean"]
            row = dict(workload=w, device="CPU", stage=d["stage"], n=n, variant=d["flags"], threads=d["threads"], rounds=1,
                       reps=d["reps"], mean_ms=f"{d['mean']:.6f}", sd_ms=f"{d['sd']:.6f}", sd_source=d["sd_source"],
                       rate=f"{d['rate']:.3f}", rate_unit=fs.WORKLOADS[w][2], x_vs_s1=f"{x:.4f}",
                       x_vs_prev=f"{mean[p] / d['mean']:.4f}" if p else "", prev=p, saved_pct=f"{(1 - 1 / x) * 100:.2f}",
                       correct=d["correct"], check=fs.check_text(f"{w}_CPU"),
                       err_vs_double_pct="" if d["err_pct"] is None else f"{d['err_pct']:.3g}", exit_codes=d["exit"],
                       run=run.name, commit=info.get("tree sha", "?"), hardware=info.get("cpu", "?"))
            rows.append([row.get(c, "") for c in head])
            cols = " | ".join(f"{s1[t] / d['mean']:.2f}×" if s1[t] else "–" for t in TAGS)
            md.append(f"| {w} | {n:,} | {d['stage']} | `{d['flags']}` | {d['threads']} | "
                      f"{fs.ms(d['mean'])} ± {d['sd']:.3g} | {cols} |")
    with open(run / "final_results.csv", "w", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows([head] + rows)
    (run / "BASELINES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
