#!/usr/bin/env python3
"""
Compute expected output vectors for the 2:4 sparse test.

Mirrors the ComputeExpectedOutputs function in src/Top/testbench.cpp,
implementing the full Pruner → Datapath → Scale → ActConvert pipeline.
"""

# ---------------------------------------------------------------------------
# Constants from src/include/Spec.h
# ---------------------------------------------------------------------------
M          = 4       # kSparseM
V          = 16      # kVectorSize
L          = 16      # kNumVectorLanes
G          = V // M  # kNumSparseGroups = 4
ACC_SCALE  = 167     # kAccumScale
ACC_SHIFT  = 11      # kAccumShift
ACT_MAX    = 32767   # kActWordMax  = (1 << 15) - 1
ACT_MIN    = -32767  # kActWordMin

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hex_to_bytes(h):
    """128-bit hex string → list of 16 unsigned bytes, index 0 = LSB."""
    h = h.zfill(32)
    return list(reversed(bytes.fromhex(h)))

def bytes_to_hex(b):
    """List of 16 unsigned bytes (index 0 = LSB) → 128-bit hex string."""
    return ''.join(f'{x:02x}' for x in reversed(b))

# ---------------------------------------------------------------------------
# Pruner  (src/Top/GBPartition/GBModule/Pruner/Pruner.h)
# ---------------------------------------------------------------------------

def cas(vals, idxs, a, b):
    """Compare-and-swap: place larger value at position a."""
    if vals[a] < vals[b]:
        vals[a], vals[b] = vals[b], vals[a]
        idxs[a], idxs[b] = idxs[b], idxs[a]

def prune_group(vals, idxs):
    """M=4 CAS selection network (3 stages)."""
    cas(vals, idxs, 0, 1)
    cas(vals, idxs, 2, 3)
    cas(vals, idxs, 0, 3)
    cas(vals, idxs, 1, 2)
    cas(vals, idxs, 0, 1)

def pruner(dense_in, N):
    """
    Prune M/N dense vectors → one interleaved sparse vector.

    dense_in: list of M vectors (each a list of V unsigned bytes).
    N:        sparsity numerator (top-N kept per M-group).
    Returns:  (values_out, index_out) each length V.
    """
    pv = [[[0]*M for _ in range(G)] for _ in range(M)]
    pi = [[[0]*M for _ in range(G)] for _ in range(M)]

    for v in range(M):
        for g in range(G):
            gv = [dense_in[v][g * M + k] for k in range(M)]
            gi = list(range(M))
            prune_group(gv, gi)
            for k in range(M):
                pv[v][g][k] = gv[k]
                pi[v][g][k] = gi[k]

    values_out = [0] * V
    index_out  = [0] * V
    for g in range(G):
        for s in range(M):
            vec  = s // N
            elem = s - vec * N
            pos  = g * M + s
            values_out[pos] = pv[vec][g][elem]
            index_out[pos]  = pi[vec][g][elem]

    return values_out, index_out

# ---------------------------------------------------------------------------
# Datapath  (src/Top/PEPartition/PEModule/PECore/Datapath/Datapath.h)
# ---------------------------------------------------------------------------

def datapath(weight_vecs, input_vec, index_vec):
    """
    Sparse dot product: dp_out[lane][slot].

    dp_out[i][s] = Σ_g input[g*M+s] * weight[i][g*M + index[g*M+s]]
    """
    dp_out = [[0]*M for _ in range(L)]
    for i in range(L):
        for s in range(M):
            total = 0
            for g in range(G):
                pos   = g * M + s
                w_pos = g * M + index_vec[pos]
                total += input_vec[pos] * weight_vecs[i][w_pos]
            dp_out[i][s] = total
    return dp_out

# ---------------------------------------------------------------------------
# Scale + Activation conversion
# (PECore::RunScale  +  ActUnit::PushOutput  +  ConvertToActOutput)
# ---------------------------------------------------------------------------

def convert_to_output_byte(scaled):
    """
    ac_fixed<16,4,true> → ac_fixed<8,4,true,AC_RND,AC_SAT> → 8-bit unsigned.

    Drops 8 fractional bits with rounding, saturates to signed 8-bit.
    """
    rounded = (scaled + 128) >> 8        # AC_RND: add 0.5 ULP of target
    rounded = max(-128, min(127, rounded))  # AC_SAT
    return rounded & 0xFF

# ---------------------------------------------------------------------------
# Full pipeline  (mirrors testbench.cpp ComputeExpectedOutputs)
# ---------------------------------------------------------------------------

def compute_expected_outputs(input_vecs, weight_vecs):
    sparse_n_seq = [4, 2, 1]
    all_results = []

    for run, N in enumerate(sparse_n_seq):
        S = M // N
        phase_results = []

        if S == 1:
            pruned_values  = list(input_vecs[0])
            pruned_indices = [j % M for j in range(V)]
        else:
            dense_buf = []
            for v in range(M):
                dense_buf.append(list(input_vecs[v]) if v < S else [0]*V)
            pruned_values, pruned_indices = pruner(dense_buf, N)

        dp_out = datapath(weight_vecs, pruned_values, pruned_indices)

        for v in range(S):
            result_vec = []
            for i in range(L):
                combined = sum(dp_out[i][s] for s in range(v * N, (v + 1) * N))
                scaled = (combined * ACC_SCALE) >> ACC_SHIFT
                scaled = max(ACT_MIN, min(ACT_MAX, scaled))
                result_vec.append(convert_to_output_byte(scaled))
            phase_results.append(result_vec)

        all_results.append(phase_results)

    return all_results

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    input_hex = [
        "298E1EFC3652115C5D0340C6761D3767",
        "1A2B3C4D5E6F708192A3B4C5D6E7F801",
        "0F1E2D3C4B5A69788796A5B4C3D2E1F0",
        "12345678ABCDEF0123456789ABCDEF01",
    ]
    weight_hex = [
        "C74278675C7F32026BD421D788E1D68C",
        "D0319B6C21E7A2FDA174272E5EC23966",
        "5781547CB8E9DD33A331DDE2178B1B85",
        "4C8C4B8304BCB9614E92D9208D22BBEB",
        "67AD5414A9D9B7200DC7A487C5BFA479",
        "69AB46F7D70083F70292B32C4A09CF2D",
        "161F65749B261E3FD103A7F427208FCB",
        "AABCB5EFB2819ED0ED6A7A4AE1356000",
        "F6D7D9415D2D4CDAC59C9EC4A9695EE4",
        "17899ACBF78E9E7F7F1519733E0DFD81",
        "FCFD96D169A343A4ACC647814E3AD635",
        "5C0F148DE065D4848582459D58371BA5",
        "CC77DBF7B30AE0F6A96684FC1E5515A8",
        "C5AA491813F2CD9DC97FD011DF439320",
        "B8E6F69A72129DD4520BE5B52C4EE908",
        "38B305DEDFD4E551679295D0AE2D9CD6",
    ]

    input_vecs  = [hex_to_bytes(h) for h in input_hex]
    weight_vecs = [hex_to_bytes(h) for h in weight_hex]

    results = compute_expected_outputs(input_vecs, weight_vecs)

    print("Expected output vectors for 2:4 sparse test")
    print("=" * 60)
    for run, (N, phase) in enumerate(zip([4, 2, 1], results)):
        S = M // N
        print(f"\nPhase {run+1}: sparse_n={N}, S={S} ({S} output vectors)")
        for v, vec in enumerate(phase):
            h = bytes_to_hex(vec)
            print(f"  output[{v}] = 0x{h}")

    # Cross-check against known Phase 3 values
    expected_p3 = [
        "2820102c1c211e1e261c2112151b171b",
        "222a14221525251e1b20231718151421",
        "24160a291d161926112214131a1b1619",
        "2f2b1c271e232c18201c252123211721",
    ]
    print("\n" + "=" * 60)
    print("Phase 3 cross-check against known expected values:")
    ok = True
    for v, (computed, expected) in enumerate(zip(results[2], expected_p3)):
        ch = bytes_to_hex(computed)
        status = "PASS" if ch == expected else "FAIL"
        if ch != expected:
            ok = False
        print(f"  vec[{v}]: {status}  computed=0x{ch}  expected=0x{expected}")
    print("=" * 60)
    print(f"Cross-check: {'ALL PASS' if ok else 'FAILED'}")

    # Print in formats for SV / C / CSV
    print("\n\n--- SV format ---")
    phase_labels = [(4, 1), (2, 2), (1, 4)]
    addr_base = 0x33500400
    for run, (N, phase) in enumerate(zip([4, 2, 1], results)):
        S = M // N
        print(f"    // Phase {run+1} (sparse_n={N}): {S} output(s)")
        for v, vec in enumerate(phase):
            h = bytes_to_hex(vec)
            addr = addr_base + v * 0x100
            print(f"    top_read('{{32'h{addr:08X}, '0, 128'h{h}}});")

    print("\n--- C format ---")
    for run, (N, phase) in enumerate(zip([4, 2, 1], results)):
        S = M // N
        print(f"  // Phase {run+1} (sparse_n={N}): {S} output(s)")
        for v, vec in enumerate(phase):
            addr = addr_base + v * 0x100
            d = [0]*4
            for i in range(4):
                d[i] = sum(vec[i*4 + b] << (b*8) for b in range(4))
            print(f"  rd = (AxiReadCommand){{0x{addr:08X}, {{0}}, {{0x{d[0]:08x}, 0x{d[1]:08x}, 0x{d[2]:08x}, 0x{d[3]:08x}}}}};")
            print(f"  if (top_read(bar_handle, &rd)) rc = 1;")

    print("\n--- CSV format ---")
    for run, (N, phase) in enumerate(zip([4, 2, 1], results)):
        S = M // N
        print(f"# Phase {run+1} (sparse_n={N})")
        for v, vec in enumerate(phase):
            addr = addr_base + v * 0x100
            h = bytes_to_hex(vec)
            print(f"2,R,0x{addr:08X},0x{h},0")

if __name__ == "__main__":
    main()
