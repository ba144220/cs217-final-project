# CS217 Final Project: Acceleration of spMM for pruned Neural Networks

# Run and setup

```bash
# launch the cad environment
/farmshare/home/classes/ee/admin/software/bin/rhel8.sh
source setup.csh
```

# N:M Activation Sparsity Pruning

## What is N:M sparsity pruning?

N:M sparsity pruning keeps only **N out of every M** consecutive elements in a vector, zeroing out the rest. The N elements with the largest magnitudes are selected, and their **indices within the group** are stored alongside the values.

**Example (2:4 sparsity):** Given the vector `[2, 3, 6, 1, 4, 5, 7, 8]`, we split it into groups of M=4:

| Group     | Elements     | Keep (top 2) | Indices (within group) |
|-----------|--------------|--------------|------------------------|
| Group 0   | [2, 3, 6, 1] | [3, 6]      | [1, 2]                 |
| Group 1   | [4, 5, 7, 8] | [7, 8]      | [2, 3]                 |

Result: values = `[3, 6, 7, 8]`, indices = `[1, 2, 2, 3]`.

## Datapath design

The hardware fixes a group size `kSparseM` (M) at design time, while **N is configurable at runtime**. The following example uses **M=4** with a MAC array of **16 positions** (4 groups of 4).

### Key idea: trading sparsity for throughput

Since each vector only uses N out of M positions per group, we can **interleave M/N vectors** into the same MAC array and process them simultaneously. The adder tree is structured so that partial sums for each vector can be read at different levels.

| Sparsity | Vectors processed | Positions per vector per group | Output read from       |
|----------|-------------------|-------------------------------|------------------------|
| N=4 (dense)   | 1 (a)        | 4 (all positions)             | Top of adder tree      |
| N=2 (2:4)     | 2 (a, b)     | 2 each                        | Second level           |
| N=1 (1:4)     | 4 (a, b, c, d) | 1 each                      | Third level            |

### Interleaving layout

Each row is one MAC unit. The "idx" column shows the element's **original position within its M-group** (used to select the correct weight via a mux).

```
pos_id │      4:4 (N=4)     │      2:4 (N=2)     │      1:4 (N=1)     │ weight
───────┼─────────────────────┼─────────────────────┼─────────────────────┼───────
  0    │  a0   idx=0         │  a0   idx=0         │  a0   idx=0         │  w0
  1    │  a1   idx=1         │  a2   idx=2         │  b3   idx=3         │  w1
  2    │  a2   idx=2         │  b1   idx=1         │  c2   idx=2         │  w2
  3    │  a3   idx=3         │  b2   idx=2         │  d2   idx=2         │  w3
       │                     │                     │                     │
  4    │  a4   idx=0         │  a5   idx=1         │  a6   idx=2         │  w4
  5    │  a5   idx=1         │  a6   idx=2         │  b5   idx=1         │  w5
  6    │  a6   idx=2         │  b7   idx=3         │  c7   idx=3         │  w6
  7    │  a7   idx=3         │  b4   idx=0         │  d4   idx=0         │  w7
       │                     │                     │                     │
  8    │  a8   idx=0         │  a11  idx=3         │  a8   idx=0         │  w8
  9    │  a9   idx=1         │  a10  idx=2         │  b9   idx=1         │  w9
 10    │  a10  idx=2         │  b10  idx=2         │  c8   idx=0         │  w10
 11    │  a11  idx=3         │  b11  idx=3         │  d11  idx=3         │  w11
       │                     │                     │                     │
 12    │  a12  idx=0         │  a14  idx=2         │  a14  idx=2         │  w12
 13    │  a13  idx=1         │  a12  idx=0         │  b13  idx=1         │  w13
 14    │  a14  idx=2         │  b13  idx=1         │  c13  idx=1         │  w14
 15    │  a15  idx=3         │  b15  idx=3         │  d15  idx=3         │  w15
```

**Interleaving rule:** Within each group of 4 positions, vector **a** occupies the first N slots, vector **b** the next N, and so on.

### Adder tree structure

The adder tree is wired so that positions sharing the same slot index within each group are summed together first, enabling partial-sum extraction at every level:

```
Level 4 (top):  sum(0–15)
  ├── Level 3:  sum(0,1,4,5,8,9,12,13) ← slots 0–1 across all groups
  │   ├── Level 2:  sum(0,4,8,12)  ← slot 0 across all groups
  │   └── Level 2:  sum(1,5,9,13)  ← slot 1 across all groups
  └── Level 3:  sum(2,3,6,7,10,11,14,15) ← slots 2–3 across all groups
      ├── Level 2:  sum(2,6,10,14) ← slot 2 across all groups
      └── Level 2:  sum(3,7,11,15) ← slot 3 across all groups
```

### Output mapping

| Mode | out[0]                        | out[1]                        | out[2]           | out[3]           |
|------|-------------------------------|-------------------------------|------------------|------------------|
| N=4  | sum(0–15) = dot(a, w)         | —                             | —                | —                |
| N=2  | sum(0,1,4,5,8,9,12,13) = a·w  | sum(2,3,6,7,10,11,14,15) = b·w | —              | —                |
| N=1  | sum(0,4,8,12) = a·w           | sum(1,5,9,13) = b·w           | sum(2,6,10,14) = c·w | sum(3,7,11,15) = d·w |


## Pruning logic

Pruning happens near the memory, **before** activations are sent to the PE. It is implemented as a multi-stage combinational **selection network** built from compare-and-swap (CAS) units.

**CAS(a, b):** compares two elements and places the larger value at the lower index position.

### M=4 selection network

Running example: `x = [2, 3, 1, 4]`

**Stage 1 -- CAS within pairs**

```
CAS(x[0], x[1]),  CAS(x[2], x[3])
```

| x[0] | x[1] | x[2] | x[3] |
|------|------|------|------|
|  3   |  2   |  4   |  1   |

Each pair is now in descending order.

**Stage 2 -- CAS across pairs**

```
CAS(x[0], x[3]),  CAS(x[1], x[2])
```

| x[0] | x[1] | x[2] | x[3] |
|------|------|------|------|
|  3   |  4   |  2   |  1   |

x[0..1] now hold the **top-2** elements of the group (not necessarily sorted between themselves). **&rarr; 2:4 output**

**Stage 3 -- max of top-2** (only needed for 1:4)

```
max(x[0], x[1]) = 4
```

**&rarr; 1:4 output**

### M=8 selection network

The M=8 network extends M=4 by applying the M=4 network to each half, merging, and then refining.

Running example: `x = [2, 3, 7, 6, 5, 4, 1, 8]`

---

**Stages 1--2: Apply the M=4 network to each half independently**

Stage 1 -- CAS within pairs:

```
CAS(x[0], x[1]),  CAS(x[2], x[3]),  CAS(x[4], x[5]),  CAS(x[6], x[7])
```

| x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] |
|------|------|------|------|------|------|------|------|
|  3   |  2   |  7   |  6   |  5   |  4   |  8   |  1   |

Stage 2 -- CAS across pairs (within each half):

```
CAS(x[0], x[3]),  CAS(x[1], x[2]),  CAS(x[4], x[7]),  CAS(x[5], x[6])
```

| x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] |
|------|------|------|------|------|------|------|------|
|  6   |  7   |  2   |  3   |  5   |  8   |  4   |  1   |

x[0..1] are the top-2 of the first half; x[4..5] are the top-2 of the second half.
**&rarr; 2:4 output** (top-2 within each group of 4)

---

**Stage 3: Sort each half (same pattern as stage 1)**

```
CAS(x[0], x[1]),  CAS(x[2], x[3]),  CAS(x[4], x[5]),  CAS(x[6], x[7])
```

| x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] |
|------|------|------|------|------|------|------|------|
|  7   |  6   |  3   |  2   |  8   |  5   |  4   |  1   |

Each half is now sorted in descending order. x[0] and x[4] are the largest in each half.
**&rarr; 1:4 output** (top-1 within each group of 4)

---

**Stage 4: Merge the two sorted halves**

```
CAS(x[0], x[7]),  CAS(x[1], x[6]),  CAS(x[2], x[5]),  CAS(x[3], x[4])
```

| x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] |
|------|------|------|------|------|------|------|------|
|  7   |  6   |  5   |  8   |  2   |  3   |  4   |  1   |

x[0..3] now hold the **top-4** elements of all 8. **&rarr; 4:8 output**

---

**Stages 5--7: Apply the M=4 network to x[0..3] to further refine**

Only x[0..3] = `[7, 6, 5, 8]` need further processing.

Stage 5 -- CAS within pairs:

```
CAS(x[0], x[1]),  CAS(x[2], x[3])
```

| x[0] | x[1] | x[2] | x[3] |
|------|------|------|------|
|  7   |  6   |  8   |  5   |

Stage 6 -- CAS across pairs:

```
CAS(x[0], x[3]),  CAS(x[1], x[2])
```

| x[0] | x[1] | x[2] | x[3] |
|------|------|------|------|
|  7   |  8   |  6   |  5   |

x[0..1] are the **top-2** of all 8. **&rarr; 2:8 output**

Stage 7 -- max of top-2:

```
max(x[0], x[1]) = 8
```

**&rarr; 1:8 output**

---

### Summary: output tapping points

| Stage | Output available                           | Sparsity levels   |
|-------|--------------------------------------------|-------------------|
| 2     | Top-2 per group of 4                       | 2:4               |
| 3     | Top-1 per group of 4 (each half sorted)    | 1:4               |
| 4     | Top-4 per group of 8                       | 4:8               |
| 6     | Top-2 per group of 8                       | 2:8               |
| 7     | Top-1 per group of 8                       | 1:8               |