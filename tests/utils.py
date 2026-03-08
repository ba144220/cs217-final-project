"""
Utility functions for testing.
"""

import random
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
