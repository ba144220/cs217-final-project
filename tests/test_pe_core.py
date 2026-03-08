"""
Test the PECore module (Y=WX).

Generates 8-bit weights (16x16) and activations, applies N:M pruning, and runs
the PECore testbench in file mode for each N (1:4, 2:4, 4:4 when sparse_m=4).
Reads output and compares to Python reference (compute_y_ref_pruned +
scale_accum_to_fixed).

Fixed-point: PECore does integer MAC then RunScale: scaled = (accum * kAccumScale)
>> kAccumShift, clamped to 16-bit signed. Output has kActNumFrac=12 fractional bits.

Uses only the Python standard library (no numpy).
"""

import argparse
import subprocess
import sys
from pathlib import Path

# Ensure project root is on path when run as script
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from tests.utils import (
    L,
    V,
    compute_y_ref_pruned,
    fixed_to_float,
    format_fixed_activation,
    generate_float8_matrix,
    get_n_values,
    interleave,
    kActNumFrac,
    print_matrix_fixed_8bit,
    prune_vector,
    scale_accum_to_fixed,
)

PECORE_DIR = Path("src/Top/PEPartition/PEModule/PECore")


def write_pe_core_input_txt(
    path: Path,
    W: list,
    X: list,
    sparse_m: int,
    sparse_n: int,
) -> None:
    """
    Write PECore input file: sparse_n, W (16x16), one run's input_vec and index_vec.
    X is 16 x S with S = sparse_m // sparse_n (e.g. 2 for sparse_n=2, sparse_m=4).
    """
    S = sparse_m // sparse_n
    G = V // sparse_m
    num_vectors = S
    vectors = []
    for v in range(num_vectors):
        col = [X[i][v] for i in range(V)]
        vectors.append(col)
    all_selected = []
    for vec in vectors:
        sel_v, sel_i = prune_vector(vec, sparse_n, sparse_m, G)
        all_selected.append((sel_v, sel_i))
    input_vec, index_vec = interleave(sparse_n, num_vectors, G, sparse_m, all_selected)

    with path.open("w") as f:
        f.write(f"{sparse_n}\n")
        for i in range(L):
            f.write(" ".join(str(W[i][j]) for j in range(V)) + "\n")
        f.write(" ".join(str(int(x)) for x in input_vec) + "\n")
        f.write(" ".join(str(int(x)) for x in index_vec) + "\n")


def read_pe_core_output_txt(path: Path, L_rows: int, S: int) -> list:
    """
    Read PECore output file: S lines, each L_rows space-separated integers.
    Returns list of S vectors, each of length L_rows (result[v][i] = lane i for output vector v).
    """
    lines = path.read_text().strip().splitlines()
    if len(lines) != S:
        raise ValueError(f"Expected {S} lines, got {len(lines)}")
    result = []
    for line in lines:
        parts = line.split()
        if len(parts) != L_rows:
            raise ValueError(f"Expected {L_rows} values per line, got {len(parts)}")
        result.append([int(x) for x in parts])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PECore test: generate W/X, run testbench (file mode), verify Y=WX for 1:4, 2:4, 4:4."
    )
    parser.add_argument(
        "--sparse-m",
        type=int,
        default=4,
        choices=[4, 8],
        help="Sparsity block size M (default 4); must match sim_test_m<N> build",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--input",
        type=Path,
        default=PECORE_DIR / "pe_core_input.txt",
        help="Input txt for testbench",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PECORE_DIR / "pe_core_output.txt",
        help="Output txt from testbench",
    )
    args = parser.parse_args()

    sparse_m = args.sparse_m
    n_values = get_n_values(sparse_m)  # e.g. [1, 2, 4] for sparse_m=4

    # 1. Generate W once and X with sparse_m columns (enough for all N)
    W = generate_float8_matrix(L, V, args.seed)
    X_full = generate_float8_matrix(
        V, sparse_m, (args.seed + 1) if args.seed is not None else None
    )
    y_ref_dict = compute_y_ref_pruned(W, X_full, sparse_m, sparse_m)

    input_path = _root / args.input
    input_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = _root / args.output
    work_dir = _root / PECORE_DIR
    tb_name = f"sim_test_m{sparse_m}"

    make_ret = subprocess.run(
        ["make", tb_name],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if make_ret.returncode != 0:
        print("make failed:", make_ret.stderr or make_ret.stdout, file=sys.stderr)
        return make_ret.returncode

    # Print W once
    print("\n" + "=" * 60)
    print("W (fixed-point) — shared across all N:M modes")
    print("=" * 60)
    print_matrix_fixed_8bit("W", W, L, V)

    all_pass = True
    for sparse_n in n_values:
        S = sparse_m // sparse_n
        M_cols = S
        X = [X_full[i][:M_cols] for i in range(V)]  # 16 x M_cols

        write_pe_core_input_txt(input_path, W, X, sparse_m, sparse_n)
        print(f"\n--- N={sparse_n}:{sparse_m} (S={S} output vectors) ---")
        print(f"Wrote {input_path} (X 16x{M_cols})")

        ret = subprocess.run(
            [
                str(work_dir / tb_name),
                str(input_path.resolve()),
                str(output_path.resolve()),
            ],
            cwd=work_dir,
        )
        if ret.returncode != 0:
            print(f"Testbench exited with {ret.returncode}", file=sys.stderr)
            all_pass = False
            continue
        if not output_path.exists():
            print(f"Output file {output_path} not found.", file=sys.stderr)
            all_pass = False
            continue

        y_hw_rows = read_pe_core_output_txt(output_path, L, S)
        y_ref = y_ref_dict[sparse_n]  # L x M_cols, raw accumulators

        print_matrix_fixed_8bit(f"X (N={sparse_n})", X, V, M_cols)
        print(
            f"\nY_ref (Python pruned N={sparse_n}:{sparse_m}) "
            f"[L={L} x M_cols={M_cols}] (fixed-point, {kActNumFrac} frac bits):"
        )
        for i in range(L):
            row_str = "  ".join(
                format_fixed_activation(y_ref[i][c]) for c in range(M_cols)
            )
            print(f"  [{i:2d}]  {row_str}")
        print(
            f"\nY_DUT (PECore output N={sparse_n}:{sparse_m}) "
            f"[L x M_cols] (fixed-point, {kActNumFrac} frac bits):"
        )
        for i in range(L):
            row_str = "  ".join(
                f"{fixed_to_float(y_hw_rows[c][i]):.2f}" for c in range(M_cols)
            )
            print(f"  [{i:2d}]  {row_str}")

        max_err = 0
        for i in range(L):
            for c in range(M_cols):
                ref_fixed = scale_accum_to_fixed(y_ref[i][c])
                hw_val = y_hw_rows[c][i]
                e = abs(ref_fixed - hw_val)
                if e > max_err:
                    max_err = e
        if max_err == 0:
            print(f"  N={sparse_n}:{sparse_m} PASS")
        else:
            print(f"  N={sparse_n}:{sparse_m} FAIL (max error = {max_err})", file=sys.stderr)
            all_pass = False

    print()
    if all_pass:
        print("PECore Y=WX test PASS (all N:M modes match Python pruned reference)")
        return 0
    print("PECore Y=WX test FAIL (one or more N:M modes had error)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
