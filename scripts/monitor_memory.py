"""Filter for neuron-monitor output: keeps only the device memory per logical NeuronCore, one line per sample:
'<unix time> {"<logical core>": <device bytes>, ...}' (summed over the memory categories and the runtimes).
Used by scripts/train.sh; read by scripts/run_report.py.

    neuron-monitor -c <config> | python3 -u scripts/monitor_memory.py > <name>.monitor.jsonl
"""

import json
import sys
import time


def core_bytes(d):
    """{logical core: device bytes} of one neuron-monitor sample."""
    cores = {}
    for r in d.get("neuron_runtime_data") or []:
        mu = (r.get("report") or {}).get("memory_used") or {}
        br = ((mu.get("neuron_runtime_used_bytes") or {}).get("usage_breakdown") or {}).get(
            "neuroncore_memory_usage") or {}
        for c, v in br.items():
            tot = sum(x for x in v.values() if isinstance(x, (int, float)))
            if tot:
                cores[int(c)] = cores.get(int(c), 0) + tot
    return cores


def main():
    for line in sys.stdin:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        sys.stdout.write(f"{time.time():.3f} {json.dumps(core_bytes(d))}\n")


if __name__ == "__main__":
    main()
