"""Summary of one training run (markdown on stdout, JSON next to it): throughput, step times, memory, timings.

    python scripts/run_report.py $RUNS_DIR/<name> [--monitor $LOGS_DIR/<name>.monitor.jsonl] [--json out.json]

Throughput over the steady window of the trainer's summary.json (steps --steady_from .. last full step): window tokens
divided by the continuous wall-clock time of the window (data fetch, batch building, transfer, forward/backward,
synchronization, optimizer and logging included). Device memory: peak per logical NeuronCore and per Trainium2 chip
(4 logical cores at LNC=2) from the neuron-monitor samples.
"""

import argparse
import json
from pathlib import Path

from monitor_memory import core_bytes

CORES_PER_CHIP = 4
GIB = 1024 ** 3


def monitor(path):
    """[(epoch, {logical core: device bytes})] from a <name>.monitor.jsonl of scripts/train.sh: '<epoch> {json}' per
    line, the json either per-core bytes (scripts/monitor_memory.py) or a raw neuron-monitor sample."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        ts = None
        if not line.startswith("{"):
            head, line = line.split(" ", 1)
            ts = float(head)
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue  # the last line can be cut when the monitor stops
        cores = core_bytes(d) if "neuron_runtime_data" in d else {int(c): b for c, b in d.items()}
        out.append((ts, cores))
    return out


def peaks(samples):
    core, chip = 0, 0
    for _, cores in samples:
        if not cores:
            continue
        core = max(core, max(cores.values()))
        chips = {}
        for c, b in cores.items():
            chips[c // CORES_PER_CHIP] = chips.get(c // CORES_PER_CHIP, 0) + b
        chip = max(chip, max(chips.values()))
    return core / GIB, chip / GIB


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--monitor", default=None)
    ap.add_argument("--json", default=None, help="default: <run_dir>/report.json")
    a = ap.parse_args()
    d = Path(a.run_dir)
    s = json.loads((d / "summary.json").read_text())
    recs = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.strip()]
    thr = s["throughput"]
    w = thr["steady_window"]
    t = s["timings_s"]
    window = "steady window"
    if w is None:  # fewer steps than --steady_from: report all steps (the first one includes start-up work)
        w, window = thr["all_steps"], "no steady window, all steps including the first"
    steps = t["steps"]
    out = {"run": d.name, "steps": len(recs), "steady_window": thr["steady_window"], "all_steps": thr.get("all_steps"),
           "first_step_s": steps[0] if steps else None, "env_init_s": t.get("env_init"),
           "model_load_s": t.get("model_load"), "loop_s": sum(steps), "total_s": t.get("total"),
           "loss_first": recs[0]["loss"], "loss_last": recs[-1]["loss"],
           "nonfinite_steps": s.get("nonfinite_steps"), "skipped_steps": s.get("skipped_steps"),
           "cpu_fallback_ops": s.get("cpu_fallback_ops_rank0")}
    if a.monitor:
        out["device_peak_core_gib"], out["device_peak_chip_gib"] = peaks(monitor(a.monitor))
    (Path(a.json) if a.json else d / "report.json").write_text(json.dumps(out, indent=1))
    sw = w["step_wall_s"]
    lines = [f"# Run {d.name}", "",
             "| Metric | Value |", "|---|---|",
             f"| Steps | {len(recs)} ({window}: steps {w['first_step']}-{w['last_step']}, {w['n_steps']} steps) |",
             f"| Step time median / P95 (s) | {sw['median']:.3f} / {sw['p95']:.3f} |",
             f"| Supervised tokens/s | {w['supervised_tok_s']:,.1f} |",
             f"| Non-padding tokens/s | {w['nonpad_tok_s']:,.1f} |",
             f"| Nominal tokens/s (packs x 2048) | {w['nominal_tok_s']:,.1f} |",
             f"| First step (s) | {out['first_step_s']:.1f} |",
             f"| Environment init / model load (s) | {out['env_init_s']:.1f} / {out['model_load_s']:.1f} |",
             f"| Training loop / whole job (s) | {out['loop_s']:.1f} / {out['total_s']:.1f} |",
             f"| Loss first / last step | {out['loss_first']:.6f} / {out['loss_last']:.6f} |",
             f"| Non-finite / skipped steps | {out['nonfinite_steps']} / {out['skipped_steps']} |"]
    if a.monitor:
        lines.append(f"| Device memory peak per core / per chip (GiB) | {out['device_peak_core_gib']:.2f} / "
                     f"{out['device_peak_chip_gib']:.2f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
