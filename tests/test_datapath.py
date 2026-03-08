"""
Test the Datapath module.

Generates 8-bit weights (16x16) and activations (16 x M_cols), optionally applies
N:M pruning, writes input txt for testbench.cpp, then reads output txt and evaluates:
- Absolute error (dense N:M only) vs ground truth Y = W @ X (no pruning).
- Hardware error (all N:M) vs Python pruned reference (expect 0).

Fixed-point: The Datapath does integer MAC (W*X). The raw accumulator is then
scaled in PECore RunScale() as: scaled = (accum * kAccumScale) >> kAccumShift,
clamped to 16-bit signed. That scaled value has kActNumFrac=12 fractional bits
(binary point after 12 LSBs). So real_value = scaled / 2**12.

Uses only the Python standard library (no numpy).
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Ensure project root is on path when run as script (e.g. python3 tests/test_datapath.py)
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from tests.utils import (
    L,
    V,
    compute_y_gt,
    compute_y_ref_pruned,
    format_fixed_activation,
    generate_float8_matrix,
    get_n_values,
    kActNumFrac,
    print_matrix_fixed_8bit,
    read_output_txt,
    scale_accum_to_fixed,
    write_input_txt,
)

DATAPATH_DIR = Path("src/Top/PEPartition/PEModule/PECore/Datapath")

def main() -> int:
    parser = argparse.ArgumentParser(description="Datapath test: generate data, run testbench, evaluate errors.")
    parser.add_argument("--cols", type=int, default=4, help="Number of activation columns M (default 4)")
    parser.add_argument("--sparse-m", type=int, default=4, choices=[4, 8], help="Sparsity block size (default 4)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--input", type=Path, default=DATAPATH_DIR / "datapath_input.txt", help="Input txt for testbench")
    parser.add_argument("--output", type=Path, default=DATAPATH_DIR / "datapath_output.txt", help="Output txt from testbench")
    args = parser.parse_args()

    M_cols = args.cols
    sparse_m = args.sparse_m
    if M_cols < 1:
        print("--cols must be >= 1", file=sys.stderr)
        return 1
    if M_cols < sparse_m:
        print("--cols should be >= --sparse-m for all N modes", file=sys.stderr)
        return 1
    if M_cols % sparse_m != 0:
        print("--cols must be divisible by --sparse-m (so 1:N uses one pass)", file=sys.stderr)
        return 1

    # 1. Generate matrices
    W = generate_float8_matrix(L, V, args.seed)
    X = generate_float8_matrix(V, M_cols, (args.seed + 1) if args.seed is not None else None)

    # 2. Write input file
    write_input_txt(args.input, W, X, M_cols, sparse_m)
    print(f"Wrote {args.input} (W 16x16, X 16x{M_cols}, sparse_m={sparse_m})")

    work_dir = args.input.resolve().parent
    tb_name = f"sim_test_m{sparse_m}"
    # Build the testbench with make
    make_ret = subprocess.run(
        ["make", tb_name],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if make_ret.returncode != 0:
        print("make failed:", make_ret.stderr or make_ret.stdout, file=sys.stderr)
        return make_ret.returncode
    ret = subprocess.run(
        [str(work_dir / tb_name), str(args.input.resolve()), str(args.output.resolve())],
        cwd=work_dir,
    )
    if ret.returncode != 0:
        print(f"Testbench exited with {ret.returncode}", file=sys.stderr)
        return ret.returncode
    print(f"Testbench wrote {args.output}")

    # 3. Read testbench output (must exist if we didn't run)
    if not args.output.exists():
        print(f"Output file {args.output} not found. Run testbench first (e.g. --run-tb).", file=sys.stderr)
        return 1

    y_hw_by_n = read_output_txt(args.output, M_cols, sparse_m)
    y_ref = compute_y_ref_pruned(W, X, M_cols, sparse_m)
    Y_gt = compute_y_gt(W, X, M_cols)

    n_values = get_n_values(sparse_m)

    # Print W, X, and all Y in pretty fixed-point form (same Y shape for all modes)
    print("\n" + "=" * 60)
    print("W, X, and Y (fixed-point) — same Y=W@X for all sparsity modes")
    print("=" * 60)
    print_matrix_fixed_8bit("W", W, L, V)
    print_matrix_fixed_8bit("X", X, V, M_cols)

    # Y ground truth: 16 x M_cols (no pruning)
    print(f"\nY_gt (ground truth, no pruning) [L={L} x M_cols={M_cols}] (fixed-point, {kActNumFrac} frac bits):")
    for i in range(L):
        row_str = "  ".join(format_fixed_activation(Y_gt[i][c]) for c in range(M_cols))
        print(f"  [{i:2d}]  {row_str}")

    # Y from DUT: one matrix per N (same shape L x M_cols; accuracy differs by N)
    for N in n_values:
        y_dut = y_hw_by_n[N]
        num_runs = M_cols // (sparse_m // N)
        print(f"\nY_DUT N={N}:{sparse_m} ({num_runs} pass(es)) [L x M_cols] (fixed-point, {kActNumFrac} frac bits):")
        for i in range(L):
            row_str = "  ".join(format_fixed_activation(y_dut[i][c]) for c in range(M_cols))
            print(f"  [{i:2d}]  {row_str}")
    print()

    # 4. Absolute error (all N) vs ground truth Y_gt: shows how pruning affects accuracy
    # Report in real units (same scale as printed Y): error / 2^kActNumFrac
    num_elements = L * M_cols
    scale_to_real = 1.0 / (1 << kActNumFrac)
    print(f"\nAbsolute error vs ground truth Y=W@X (no pruning), in real units (same scale as printed Y):")
    for N in n_values:
        y_hw = y_hw_by_n[N]
        abs_errors = []
        for i in range(L):
            for c in range(M_cols):
                ref_fixed = scale_accum_to_fixed(Y_gt[i][c])
                hw_fixed = scale_accum_to_fixed(y_hw[i][c])
                abs_errors.append(abs(ref_fixed - hw_fixed) * scale_to_real)
        abs_error_max = max(abs_errors)
        abs_error_avg = sum(abs_errors) / num_elements if num_elements else 0
        expect_zero = N == sparse_m
        status = "PASS (no pruning)" if expect_zero else "pruning loss"
        print(f"  N={N}:{sparse_m}  max = {abs_error_max:.4f}, avg = {abs_error_avg:.4f} (sum/{num_elements})  [{status}]")

    # 5. Hardware error (all N): Y_hw[N] vs Y_ref[N] in fixed-point space (same Y, expect 0)
    print("\nHardware error (DUT vs Python pruned reference, fixed-point comparison):")
    all_zero = True
    for N in n_values:
        y_hw = y_hw_by_n[N]
        y_ref_n = y_ref[N]
        max_err = 0
        for i in range(L):
            for c in range(M_cols):
                ref_fixed = scale_accum_to_fixed(y_ref_n[i][c])
                hw_fixed = scale_accum_to_fixed(y_hw[i][c])
                e = abs(ref_fixed - hw_fixed)
                if e > max_err:
                    max_err = e
        if max_err != 0:
            all_zero = False
            print(f"  N={N}:{sparse_m} max error = {max_err}")
    if all_zero:
        print("  All modes: 0 error (PASS)")
    else:
        print("  Some modes had non-zero error (FAIL)")

    return 0 if all_zero else 1


if __name__ == "__main__":
    sys.exit(main())
