"""Reduce per-request traces into repeat-level metrics and a local report."""

import csv
import json
from statistics import median

import numpy as np


def summarize(result):
    case, rows = result["case"], result["requests"]
    if len(rows) != case["n"]:
        raise ValueError("Incomplete trace")
    metrics = dict(
        case,
        seconds=result["seconds"],
        tok_s=sum(r["outputs"] for r in rows) / result["seconds"],
        cached_pct=100
        * sum(r["cached"] for r in rows)
        / sum(r["inputs"] for r in rows),
    )
    for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
        for p in (50, 99):
            metrics[f"p{p}_{key}"] = float(np.percentile([r[key] for r in rows], p))
    return metrics


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def report(root, ttft, tpot, plot=True):
    config = json.loads((root / "config.json").read_text())
    rows = []
    requests = []
    for i, case in enumerate(config["plan"]):
        path = root / "raw" / f"{i:03}.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["case"] != case:
                raise ValueError(f"Unexpected configuration in {path}")
            rows.append(summarize(result))
            if plot:
                requests.extend({"run": i, **r} for r in result["requests"])
    write_csv(root / "summary.csv", rows)
    if not plot:
        return
    if len(rows) != len(config["plan"]):
        raise RuntimeError("Partial run. See summary.csv and resume before ranking.")
    write_csv(root / "requests.csv", requests)
    groups = {}
    for row in rows:
        key = (row["kind"], row["concurrency"], row["shared"], row["apc"])
        groups.setdefault(key, []).append(row)
    sweep, pairs = [], []
    for (kind, c, shared, on), runs in groups.items():
        if kind == "sweep":
            sweep.append(
                {
                    "concurrency": c,
                    "tok_s": median(r["tok_s"] for r in runs),
                    "worst_p99_ttft_ms": max(r["p99_ttft_ms"] for r in runs),
                    "worst_p99_tpot_ms": max(r["p99_tpot_ms"] for r in runs),
                }
            )
        elif on:
            baseline = groups[kind, c, shared, False]
            for a, b in zip(runs, baseline, strict=True):
                pairs.append(
                    {
                        "shared": shared,
                        "rep": a["rep"],
                        "cached_pct": a["cached_pct"],
                        "off_cached_pct": b["cached_pct"],
                        "throughput_ratio": a["tok_s"] / b["tok_s"],
                        "ttft_reduction_pct": 100
                        * (1 - a["p50_ttft_ms"] / b["p50_ttft_ms"]),
                        "p99_ttft_reduction_pct": 100
                        * (1 - a["p99_ttft_ms"] / b["p99_ttft_ms"]),
                    }
                )
    write_csv(root / "sweep.csv", sweep)
    write_csv(root / "pairs.csv", pairs)
    eligible = [
        r
        for r in sweep
        if r["worst_p99_ttft_ms"] <= ttft and r["worst_p99_tpot_ms"] <= tpot
    ]
    best = max(eligible, key=lambda r: r["tok_s"], default=None)
    lines = [
        f"# {config['profile']} | {config['device']}",
        "",
        f"Budgets per repeat: p99 TTFT ≤ {ttft:g} ms and p99 TPOT ≤ {tpot:g} ms.",
        (
            f"Highest median throughput within budget: {best['tok_s']:.1f} output tok/s "
            f"at concurrency {best['concurrency']}."
            if best
            else "No tested concurrency met both budgets."
        ),
        "",
        "Paired APC results (median of per-repeat comparisons)",
        "",
        "| Shared tokens | Cached input % (on) | Throughput on/off | p50 TTFT reduction | p99 TTFT reduction |",
        "|---:|---:|---:|---:|---:|",
    ]
    levels = sorted({p["shared"] for p in pairs})
    for level in levels:
        group = [p for p in pairs if p["shared"] == level]
        cached, ratio, p50, p99 = [
            median(p[k] for p in group)
            for k in (
                "cached_pct",
                "throughput_ratio",
                "ttft_reduction_pct",
                "p99_ttft_reduction_pct",
            )
        ]
        lines.append(
            f"| {level} | {cached:.1f} | {ratio:.3f}× | {p50:.1f}% | {p99:.1f}% |"
        )
    if any(
        p["off_cached_pct"]
        or (p["shared"] and not p["cached_pct"])
        or (not p["shared"] and p["cached_pct"])
        for p in pairs
    ):
        lines.append(
            "\n**Warning** Unexpected cache counters. Check logs before attributing gains to APC."
        )
    if config["profile"] != "full":
        lines.append("\nExploratory only. Small samples make tail estimates unstable.")
    lines.extend(
        ["", "![Concurrency](concurrency.png)", "", "![Prefix caching](prefix.png)"]
    )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    from plot import draw

    draw(root, ttft, tpot)
