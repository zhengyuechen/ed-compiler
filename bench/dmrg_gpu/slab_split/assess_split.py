"""Check the warm split run against its archived clean reference."""
import argparse
import json
from pathlib import Path


def assess(reference, run):
    baseline, measured = reference["summary"], run["summary"]
    rows = run["slab_split"]
    visits = [visit for row in rows for visit in row["visits"]]
    slab_keys = ("slab_sl", "slab_sr", "slab_hr")
    parts = {key: sum(row["seconds"][key] for row in rows) for key in slab_keys}
    total = measured["seconds_by_part"]["slab"]
    calls = sum(v["calls"] for v in visits)
    layers = {}
    for r in (2, 4, 6):
        samples = [v for v in visits if v["r"] == r and v["calls"]]
        copy_bytes = 16 * sum(v["calls"] * v["n"] for v in samples)
        copy_time = sum(v["seconds"]["copy_out"] for v in samples)
        bandwidth = copy_bytes / copy_time if copy_time > 0 else 0.0
        layer = {"calls": sum(v["calls"] for v in samples), "copy_bytes_per_s": bandwidth}
        for name, size, present in (("slab_sl", "SL_size", "hasL"), ("slab_sr", "SR_size", "hasR")):
            active = [v for v in samples if v[present]]
            outputs = sum(v["calls"] * v[size] for v in active)
            seconds = sum(v["seconds"][name] for v in active)
            per_output = seconds / outputs if outputs else None
            # 2.8 reads per output is the proposed YC8 traffic model.
            ratio = per_output * bandwidth / (8 * (1 + 2.8)) if per_output is not None and bandwidth else None
            layer[name] = {"seconds": seconds, "outputs": outputs,
                           "seconds_per_output": per_output, "ratio_to_traffic_model": ratio}
        layers[str(r)] = layer
    ring_fraction = sum(v[k]["seconds"] for v in layers.values() for k in slab_keys[:2]) / total if total else 0.0
    matched_rows = len(reference["sweeps"]) == len(run["sweeps"])
    matched_rows = matched_rows and all(a["E"] == b["E"] and a["products"] == b["products"]
                                         for a, b in zip(reference["sweeps"], run["sweeps"]))
    checks = {
        "yc8_acceptance_input": tuple(measured[k] for k in ("N", "nup", "K", "D", "seed")) == (56, 28, 0, 2400, 0)
                                and all(measured[k] == baseline[k] for k in ("N", "nup", "K", "D", "seed")),
        "production_gpu_path": measured["which"] == "1slabsplit" and baseline["which"] == "1slab"
                               and "H100" in measured["device"] and all(v["grouped"] for v in visits),
        "same_energy_and_residual": measured["E"] == baseline["E"]
                                    and measured["true_residual_final"] == baseline["true_residual_final"],
        "same_sweep_trajectory": matched_rows,
        "products": calls == measured["products"] == baseline["products"] == 3716
                    and sum(row["k"] for row in run["reslog"]) == calls,
        "timing_window": abs(total - 39.20) <= 0.05,
        "split_reconciliation": abs(sum(parts.values()) - total) < 1e-6,
    }
    gate = {"ring_share_gt_80_percent": ring_fraction > 0.8,
            "all_six_ratios_ge_1p5": all(v[k]["ratio_to_traffic_model"] is not None and
                                          v[k]["ratio_to_traffic_model"] >= 1.5
                                          for v in layers.values() for k in slab_keys[:2])}
    return {"checks": checks, "gate": gate,
            "eligible_for_lookup_experiment": all(checks.values()) and all(gate.values()),
            "slab_split_seconds": parts, "slab_seconds": total, "ring_fraction": ring_fraction,
            "ring_layers": layers, "run_seconds": measured["run_seconds"],
            "pool_peak_GiB": measured["pool_peak_GiB"], "E": measured["E"],
            "true_residual_final": measured["true_residual_final"], "products": calls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("warm", type=Path)
    args = parser.parse_args()
    report = assess(json.loads(args.reference.read_text()), json.loads(args.warm.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(report["checks"].values()):
        raise SystemExit(1)

