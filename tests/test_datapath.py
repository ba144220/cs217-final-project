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
import random
import subprocess
import sys
from pathlib import Path

# Match Spec.h
V = 16  # kVectorSize
L = 16  # kNumVectorLanes

# Fixed-point (PECore RunScale and Spec.h)
kAccumScale = 167
kAccumShift = 11
kActNumFrac = 12  # activation output has 12 fractional bits (binary point here)
kActWordWidth = 16
kActWordMax = (1 << (kActWordWidth - 1)) - 1   # 32767
kActWordMin = -kActWordMax                      # -32767


def scale_accum_to_fixed(accum: int) -> int:
    """Convert raw accumulator to fixed-point activation value (same as PECore RunScale)."""
    scaled = (accum * kAccumScale) >> kAccumShift
    if scaled > kActWordMax:
        return kActWordMax
    if scaled < kActWordMin:
        return kActWordMin
    return scaled


def fixed_to_float(fixed_val: int) -> float:
    """Interpret scaled 16-bit value as fixed-point with kActNumFrac frac bits."""
    return fixed_val / (1 << kActNumFrac)


# 8-bit inputs: unsigned (0..255), display as fixed-point (0.8 format = val/256)
kInputFracBits = 8


def format_fixed_8bit(val: int) -> str:
    """Format unsigned 8-bit value as fixed-point decimal (val / 256, range 0..1)."""
    r = val / 256.0
    return f"{r:.2f}"


def format_fixed_activation(accum: int) -> str:
    """Format accumulator as activation fixed-point (scale then val / 2^kActNumFrac)."""
    scaled = scale_accum_to_fixed(accum)
    r = fixed_to_float(scaled)
    return f"{r:.2f}"


def print_matrix_fixed_8bit(name: str, mat: list, rows: int, cols: int) -> None:
    """Print a matrix of 8-bit values as pretty fixed-point (0.8 format, val/256)."""
    print(f"\n{name} [{rows}x{cols}] (fixed-point, {kInputFracBits} frac bits):")
    for i in range(rows):
        row_str = "  ".join(format_fixed_8bit(mat[i][j]) for j in range(cols))
        print(f"  [{i:2d}]  {row_str}")


def print_matrix_activation(name: str, raw_accum_rows: list, nrows: int, ncols: int) -> None:
    """Print a matrix of raw accumulators as pretty fixed-point activation (scale + 12 frac)."""
    print(f"\n{name} [{nrows}x{ncols}] (fixed-point: scaled accum, {kActNumFrac} frac bits):")
    for i in range(nrows):
        row_str = "  ".join(
            format_fixed_activation(raw_accum_rows[i][j]) for j in range(ncols)
        )
        print(f"  [{i:2d}]  {row_str}")


def get_n_values(sparse_m: int) -> list:
    """N values for N:M sparsity: 1, 2, 4, ... up to M (powers of 2)."""
    n_vals = []
    n = 1
    while n <= sparse_m:
        n_vals.append(n)
        n *= 2
    return n_vals


def generate_float8_matrix(rows: int, cols: int, seed: int | None = None) -> list:
    """Generate 8-bit unsigned matrix (0..255) for Datapath. Spec uses NVUINTW(8); DUT does unsigned multiply."""
    if seed is not None:
        rng = random.Random(seed)
    else:
        rng = random.Random()
    return [[rng.randint(0, 255) for _ in range(cols)] for _ in range(rows)]


def prune_vector(vec: list, N: int, M: int, G: int) -> tuple:
    """
    Per-group top-N by magnitude. Returns (selected_vals, selected_idxs) where
    selected_vals[g][k], selected_idxs[g][k] for g in range(G), k in range(N).
    Matches C++ prune_vector.
    """
    selected_vals = [[0] * N for _ in range(G)]
    selected_idxs = [[0] * N for _ in range(G)]
    for g in range(G):
        start = g * M
        group = [vec[start + k] for k in range(M)]
        # Sort indices by magnitude descending (top-N first)
        indexed = [(abs(group[k]), k) for k in range(M)]
        indexed.sort(key=lambda x: -x[0])
        for k in range(N):
            orig_idx = indexed[k][1]
            selected_vals[g][k] = group[orig_idx]
            selected_idxs[g][k] = orig_idx
    return selected_vals, selected_idxs


def interleave(
    N: int, num_vectors: int, G: int, M: int,
    all_selected_vals: list,
) -> tuple:
    """
    Build interleaved input and index vectors from pruned vectors.
    all_selected_vals[v] = (selected_vals, selected_idxs) for vector v.
    Matches C++ interleave layout: pos = g*M + v*N + k.
    """
    input_out = [0] * V
    index_out = [0] * V
    for g in range(G):
        for v in range(num_vectors):
            sel_vals, sel_idxs = all_selected_vals[v]
            for k in range(N):
                pos = g * M + v * N + k
                input_out[pos] = int(sel_vals[g][k]) & 0xFF
                index_out[pos] = int(sel_idxs[g][k])
    return input_out, index_out


def write_input_txt(
    path: Path,
    W: list,
    X: list,
    M_cols: int,
    sparse_m: int,
) -> None:
    """
    Write datapath_input.txt. Same Y=WX for all modes; passes depend on N:
    - 4:4 -> 4 passes (1 column each)
    - 2:4 -> 2 passes (2 columns each)
    - 1:4 -> 1 pass (4 columns)
    Order: for each N, for each run in 0..num_runs-1, one block (num_runs = M_cols / num_vectors).
    """
    G = V // sparse_m
    n_values = get_n_values(sparse_m)

    with path.open("w") as f:
        f.write(f"{M_cols} {sparse_m}\n")
        for i in range(L):
            f.write(" ".join(str(W[i][j]) for j in range(V)) + "\n")

        for N in n_values:
            num_vectors = sparse_m // N
            num_runs = M_cols // num_vectors
            for run in range(num_runs):
                vectors = []
                for v in range(num_vectors):
                    col_idx = run * num_vectors + v
                    vectors.append([X[i][col_idx] for i in range(V)])
                all_selected = []
                for vec in vectors:
                    sel_v, sel_i = prune_vector(vec, N, sparse_m, G)
                    all_selected.append((sel_v, sel_i))
                input_vec, index_vec = interleave(N, num_vectors, G, sparse_m, all_selected)
                f.write(" ".join(str(int(x)) for x in input_vec) + "\n")
                f.write(" ".join(str(int(x)) for x in index_vec) + "\n")


def read_output_txt(path: Path, M_cols: int, sparse_m: int) -> dict:
    """
    Read datapath_output.txt. Order: for each N, for each run in 0..num_runs-1.
    Returns dict[N] = (L, M_cols) matrix Y for that sparsity mode (same shape for all N).
    """
    n_values = get_n_values(sparse_m)
    lines = path.read_text().strip().splitlines()
    idx = 0
    y_hw_by_n = {}
    for N in n_values:
        num_vectors = sparse_m // N
        num_runs = M_cols // num_vectors
        # Build Y (L x M_cols) for this N: columns filled from runs
        y_n = [[0] * M_cols for _ in range(L)]
        for run in range(num_runs):
            block = [[0] * L for _ in range(num_vectors)]
            for i in range(L):
                parts = lines[idx].split()
                idx += 1
                assert len(parts) == num_vectors
                for v in range(num_vectors):
                    block[v][i] = int(parts[v])
            for v in range(num_vectors):
                col = run * num_vectors + v
                for i in range(L):
                    y_n[i][col] = block[v][i]
        y_hw_by_n[N] = y_n
    return y_hw_by_n


def compute_y_ref_pruned(
    W: list, X: list, M_cols: int, sparse_m: int
) -> dict:
    """
    For each N, compute reference Y (L x M_cols) using Python pruning: per column c,
    zero out non-top-N per group in X[:,c], then Y[:,c] = W @ X_pruned. Same shape Y for all N.
    """
    G = V // sparse_m
    n_values = get_n_values(sparse_m)
    result = {}
    for N in n_values:
        y_n = [[0] * M_cols for _ in range(L)]
        for c in range(M_cols):
            vec = [X[i][c] for i in range(V)]
            zeroed = [0] * V
            for g in range(G):
                start = g * sparse_m
                group = [vec[start + k] for k in range(sparse_m)]
                indexed = [(abs(group[k]), k) for k in range(sparse_m)]
                indexed.sort(key=lambda x: -x[0])
                for k in range(N):
                    orig_idx = indexed[k][1]
                    zeroed[start + orig_idx] = group[orig_idx]
            for i in range(L):
                y_n[i][c] = sum(W[i][j] * zeroed[j] for j in range(V))
        result[N] = y_n
    return result


def compute_y_gt(W: list, X: list, M_cols: int) -> list:
    """Ground truth Y = W @ X (no pruning). Shape (L, M_cols)."""
    Y = [[0] * M_cols for _ in range(L)]
    for i in range(L):
        for c in range(M_cols):
            Y[i][c] = sum(W[i][j] * X[j][c] for j in range(V))
    return Y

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
