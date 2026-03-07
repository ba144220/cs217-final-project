import random

random.seed(0)

# 1) Dense matrix (32x16) and vector (16x1)
W = [[random.randint(0, 255) for _ in range(16)] for _ in range(32)]
V = [random.randint(0, 255) for _ in range(16)]
golden = []

print("# --- Python Math Verification Trace ---")

# 2 & 3) Sparsify, concatenate, and verify math on the fly
for i in range(0, 32, 2):
    w_row, i_row = [], []
    
    for row_offset, r in enumerate((W[i], W[i+1])):
        acc = 0
        actual_row = i + row_offset
        
        for b in range(4):
            # Select top 2 values in 4-element block, preserving order
            idx = sorted(sorted(range(4), key=lambda x: r[b*4+x])[-2:])
            w_row.extend(r[b*4+j] for j in idx)
            i_row.extend(idx)
            
            # Accumulate the golden dot product AND print the trace
            for j in idx:
                w_val = r[b*4+j]
                v_val = V[b*4+j]
                prod = w_val * v_val
                acc += prod
                print(f"# [Py-CALC] OUT[{row_offset}] (Row {actual_row:2d}): 0x{w_val:03X} * 0x{v_val:03X} = 0x{prod:05X}")
        
        golden.append(acc)
        print(f"# [Py-CALC] SUM[{row_offset}] : 0x{acc:05X}\n#")
            
    # Reverse w_row so index 0 is at the LSB to match hardware AXI packing
    w_hex = bytes(w_row[::-1]).hex().upper()
    idx_hex = sum(v << (j*2) for j, v in enumerate(i_row))
    
    # Print Weights and Indices
    # print(f"2,W,0x{0x500000 + (i//2)*0x10:X},0x{w_hex},0")
    # print(f"2,W,0x{0x700000 + (i//2)*0x10:X},0x{idx_hex:08X},0")

# Reverse V so index 0 is at the LSB, then print dense input vector
v_hex = bytes(V[::-1]).hex().upper()
print(f"2,W,0x600000,0x{v_hex},0")

# Print the pre-calculated expected results
print("\n# --- Golden Output (32 Sparse Dot Products) ---")
for i, val in enumerate(golden):
    print(f"# Row {i:2d}: 0x{val:08X}")