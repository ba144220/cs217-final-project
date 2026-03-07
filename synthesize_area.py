#!/usr/bin/env python3
"""
Synthesize each HLS module in bottom-up dependency order and report area.

Modules are synthesized via Catapult HLS (`make hls`) in their respective
hls/ directories. After synthesis, the generated .rpt files are parsed for
area metrics and a summary table is printed.

Usage:
    python3 synthesize_area.py                  # full synthesis + report
    python3 synthesize_area.py --skip-synth     # parse existing .rpt files only
    python3 synthesize_area.py --modules PECore,ActUnit
    python3 synthesize_area.py --jobs 3
"""

import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_TOP = Path(__file__).resolve().parent

MODULE_DEFS = [
    {"name": "PECore",      "hls_dir": "hls/Top/PEPartition/PEModule/PECore"},
    {"name": "ActUnit",     "hls_dir": "hls/Top/PEPartition/PEModule/ActUnit"},
    {"name": "NMP",         "hls_dir": "hls/Top/GBPartition/GBModule/NMP"},
    {"name": "GBCore",      "hls_dir": "hls/Top/GBPartition/GBModule/GBCore"},
    {"name": "GBControl",   "hls_dir": "hls/Top/GBPartition/GBModule/GBControl"},
    {"name": "PEModule",    "hls_dir": "hls/Top/PEPartition/PEModule"},
    {"name": "GBModule",    "hls_dir": "hls/Top/GBPartition/GBModule"},
    {"name": "PEPartition", "hls_dir": "hls/Top/PEPartition"},
    {"name": "GBPartition", "hls_dir": "hls/Top/GBPartition"},
    {"name": "Top",         "hls_dir": "hls/Top"},
]

SYNTH_LEVELS = [
    ["PECore", "ActUnit", "NMP", "GBCore", "GBControl"],
    ["PEModule", "GBModule"],
    ["PEPartition", "GBPartition"],
    ["Top"],
]


def get_module_def(name):
    for m in MODULE_DEFS:
        if m["name"] == name:
            return m
    return None


def rpt_path(module_def):
    name = module_def["name"]
    return REPO_TOP / module_def["hls_dir"] / "Catapult" / f"{name}.v1" / f"{name}.rpt"


def run_synthesis(module_def):
    """Run `make hls` for a single module. Returns (name, success, message)."""
    name = module_def["name"]
    work_dir = REPO_TOP / module_def["hls_dir"]

    env = os.environ.copy()
    env["REPO_TOP"] = str(REPO_TOP)

    try:
        result = subprocess.run(
            ["make", "hls"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=7200,
            env=env,
        )
        if result.returncode != 0:
            return name, False, f"make hls failed (rc={result.returncode})\n{result.stderr[-500:]}"
        return name, True, "OK"
    except subprocess.TimeoutExpired:
        return name, False, "Timed out after 7200s"
    except Exception as e:
        return name, False, str(e)


def parse_rpt(filepath):
    """Parse a Catapult .rpt file and return area metrics dict, or None."""
    if not filepath.exists():
        return None

    text = filepath.read_text(errors="replace")

    metrics = {}

    total_area_m = re.search(
        r"TOTAL AREA \(After Assignment\):\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        text,
    )
    if total_area_m:
        metrics["area_score_raw"] = float(total_area_m.group(1))
        metrics["dsps"] = float(total_area_m.group(2))
        metrics["luts"] = float(total_area_m.group(3))
        metrics["mux_carrys"] = float(total_area_m.group(4))

    score_m = re.search(
        r"Total Area Score:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        text,
    )
    if score_m:
        metrics["total_area_score"] = float(score_m.group(3))

    for label in ["MUX", "FUNC", "LOGIC", "BUFFER", "MEM", "ROM", "REG"]:
        pat = re.compile(
            rf"^\s+{label}:\s+([\d.]+)\s+(?:\(\s*\d+%\)\s+)?([\d.]+)\s+(?:\(\s*\d+%\)\s+)?([\d.]+)",
            re.MULTILINE,
        )
        m = pat.search(text)
        if m:
            metrics[label.lower()] = float(m.group(3))

    fsm_m = re.search(
        r"^\s+FSM:\s+([\d.]+)\s+(?:\(\s*\d+%\)\s+)?([\d.]+)\s+(?:\(\s*\d+%\)\s+)?([\d.]+)",
        text,
        re.MULTILINE,
    )
    if fsm_m:
        metrics["fsm"] = float(fsm_m.group(3))

    return metrics if metrics else None


def print_summary(results, output_file=None):
    """Print a formatted area summary table."""
    header_names = ["Module", "Total Area", "DSPs", "LUTs", "MUX_CARRYs",
                    "MUX", "FUNC", "LOGIC", "ROM", "FSM"]
    col_widths = [13, 12, 8, 10, 12, 10, 10, 10, 8, 8]

    sep = "  ".join("-" * w for w in col_widths)
    header = "  ".join(f"{n:<{w}}" for n, w in zip(header_names, col_widths))

    lines = []
    lines.append("")
    lines.append("=" * len(sep))
    lines.append("  HLS Area Report (Post-Assignment)")
    lines.append("=" * len(sep))
    lines.append("")
    lines.append(header)
    lines.append(sep)

    for name, metrics in results:
        if metrics is None:
            row = f"{name:<{col_widths[0]}}  {'(no report)':^{sum(col_widths[1:]) + 2 * (len(col_widths) - 2)}}"
        else:
            vals = [
                metrics.get("total_area_score", metrics.get("area_score_raw", 0)),
                metrics.get("dsps", 0),
                metrics.get("luts", 0),
                metrics.get("mux_carrys", 0),
                metrics.get("mux", 0),
                metrics.get("func", 0),
                metrics.get("logic", 0),
                metrics.get("rom", 0),
                metrics.get("fsm", 0),
            ]
            parts = [f"{name:<{col_widths[0]}}"]
            for v, w in zip(vals, col_widths[1:]):
                parts.append(f"{v:>{w}.1f}")
            row = "  ".join(parts)
        lines.append(row)

    lines.append(sep)
    lines.append("")

    text = "\n".join(lines)
    print(text)

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(text)
        print(f"Report saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Synthesize HLS modules and report area.")
    parser.add_argument("--skip-synth", action="store_true",
                        help="Skip synthesis, only parse existing .rpt files")
    parser.add_argument("--modules", type=str, default=None,
                        help="Comma-separated list of modules to synthesize/report")
    parser.add_argument("--jobs", type=int, default=5,
                        help="Max parallel synthesis jobs per dependency level (default: 5)")
    args = parser.parse_args()

    requested = None
    if args.modules:
        requested = set(args.modules.split(","))
        for name in requested:
            if get_module_def(name) is None:
                print(f"Error: unknown module '{name}'", file=sys.stderr)
                print(f"Available: {', '.join(m['name'] for m in MODULE_DEFS)}", file=sys.stderr)
                sys.exit(1)

    if not args.skip_synth:
        failed = []
        for level_idx, level in enumerate(SYNTH_LEVELS):
            modules_to_run = [
                get_module_def(n) for n in level
                if requested is None or n in requested
            ]
            if not modules_to_run:
                continue

            names = ", ".join(m["name"] for m in modules_to_run)
            print(f"\n--- Level {level_idx}: synthesizing {names} ---")

            with ProcessPoolExecutor(max_workers=min(args.jobs, len(modules_to_run))) as pool:
                futures = {pool.submit(run_synthesis, m): m["name"] for m in modules_to_run}
                for future in as_completed(futures):
                    name, success, msg = future.result()
                    if success:
                        print(f"  [DONE] {name}")
                    else:
                        print(f"  [FAIL] {name}: {msg}", file=sys.stderr)
                        failed.append(name)

        if failed:
            print(f"\nWARNING: synthesis failed for: {', '.join(failed)}", file=sys.stderr)

    modules_to_report = [
        m for m in MODULE_DEFS
        if requested is None or m["name"] in requested
    ]

    results = []
    for m in modules_to_report:
        rpt = rpt_path(m)
        metrics = parse_rpt(rpt)
        results.append((m["name"], metrics))

    output_file = REPO_TOP / "reports" / "hls" / "area_report.txt"
    print_summary(results, output_file)


if __name__ == "__main__":
    main()
