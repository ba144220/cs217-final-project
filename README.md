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

---

# Implementation Plan: Full-System N:M Sparse Acceleration

## Goal

Extend the existing accelerator so that N:M activation sparsity translates directly into a throughput improvement of **M/N×**: 2× for 2:4, 4× for 1:4. The Datapath (slot-level MAC with index-based weight muxing) is complete. This plan covers every other module that must be created or modified, from the data format through the output pipeline.

## Convention

- **M** = `kSparseM` = 4 (compile-time constant)
- **N** = runtime-configurable sparsity level (1, 2, or 4)
- **S** = M/N = number of vectors interleaved into one input (4, 2, or 1)
- Every activation element carries **2 extra bits** (`kSparseIndexWidth = log2(M)`) encoding its original position within its M-group.
- The Datapath produces at most **4 slot sums** per lane per MAC cycle.

## Architecture overview (sparse data flow)

```
                        GBCore SRAM
                            │
                     ┌──────┴──────┐
                     │  GBControl  │
                     │  (modified) │
                     └──────┬──────┘
                            │ reads S = M/N dense vectors
                            ▼
                     ┌─────────────┐
                     │   Pruner    │  CAS selection network (new, combinational)
                     │  (per group │  prune each vector → top-N per M-group
                     │  interleave)│  interleave S vectors → 1 sparse vector + indices
                     └──────┬──────┘
                            │ SparseStreamType (values + 2-bit indices per element)
                            ▼
                       ┌─────────┐
                       │ GBSend  │  broadcast to all PEs
                       └────┬────┘
                            │
                ┌───────────┼───────────┐
                ▼           ▼           ▼
           ┌────────┐ ┌────────┐  ┌────────┐
           │ PECore │ │ PECore │  │ PECore │  (one per PE)
           │ (mod.) │ │ (mod.) │  │ (mod.) │
           └───┬────┘ └───┬────┘  └───┬────┘
               │           │           │  each produces S outputs per MAC pass
               ▼           ▼           ▼
           ┌────────┐ ┌────────┐  ┌────────┐
           │ActUnit │ │ActUnit │  │ActUnit │  (S× more data to process)
           └───┬────┘ └───┬────┘  └───┬────┘
               │           │           │
               ▼           ▼           ▼
              GBRecv ─────────────── GBControl → GBCore SRAM
```

## Throughput analysis

For a matrix-vector multiply **W** (L×D) × **x** (D×1), with `L = kNumVectorLanes = 16` and `num_input = D / kVectorSize`:

| Mode | MAC cycles | SCALE+OUT cycles | Total per S outputs | Per-output cost | Speedup vs dense |
|------|-----------|-----------------|---------------------|----------------|-----------------|
| Dense (N=4, S=1) | num_input | 1 + 1 = 2 | num_input + 3 | num_input + 3 | 1× |
| 2:4 (N=2, S=2) | num_input | 2 × 2 = 4 | num_input + 5 | (num_input + 5)/2 | **≈ 2×** |
| 1:4 (N=1, S=4) | num_input | 4 × 2 = 8 | num_input + 9 | (num_input + 9)/4 | **≈ 4×** |

For typical matrix dimensions (D ≥ 64 → num_input ≥ 4), the SCALE+OUT overhead is dominated by the MAC phase, so throughput scales as **M/N**.

## Bottleneck identification and prevention

| Stage | Potential bottleneck | Why it is NOT a bottleneck |
|-------|---------------------|---------------------------|
| **Input (GBCore → PE)** | Must supply S dense vectors per interleaved input | Pruner consumes S vectors and emits 1 sparse vector. The Pruner is invoked once per `num_input` MAC cycles, so GBControl has S cycles to read S vectors from SRAM — exactly matching the read bandwidth. |
| **Weight read** | Same as dense | Weights are shared across all interleaved vectors. No extra reads needed. |
| **MAC computation** | Same throughput | The Datapath processes one interleaved input per cycle regardless of N. The adder tree structure produces all slot sums in one combinational pass. |
| **SCALE + OUT** | S outputs per MAC pass → S extra cycles | S ≤ 4, while num_input ≥ 4 for any practical matrix. The S×2 output cycles are fully amortized over the num_input MAC cycles. |
| **ActUnit** | S× more vectors to process | ActUnit runs its instruction loop for each output vector independently. Its throughput matches PECore's output rate since PECore pushes results one at a time (blocking push). |
| **GBRecv → GBCore** | S× more write-backs | GBControl writes results as they arrive via blocking `data_in.Pop()`. The write-back bandwidth equals the PE output rate, which is throttled by the SCALE+OUT stage. No congestion. |

**Key insight:** The only stage whose cycle count grows with S is SCALE+OUT (linearly). Every other stage either stays the same (MAC, weight read) or naturally matches the S-fold throughput (input read, ActUnit, write-back). Because SCALE+OUT adds only 2S cycles per MAC pass while MAC takes `num_input` cycles, the overhead vanishes for `num_input >> S`.

## Module-by-module implementation plan

### 1. Spec.h — new types and constants

**File:** `src/include/Spec.h`

Add the following alongside existing sparse constants:

```cpp
// Packed index type: kVectorSize indices, each kSparseIndexWidth bits
const int kSparseIndexArrayWidth = kVectorSize * kSparseIndexWidth;
typedef NVUINTW(kSparseIndexArrayWidth) SparseIndexArrayType;
```

Extend `StreamType` to carry sparse indices:

```cpp
class SparseStreamType : public nvhls_message {
 public:
  VectorType data;
  SparseIndexArrayType sparse_indices;  // 16 × 2 = 32 bits
  NVUINT2 index;
  NVUINT8 logical_addr;
  static const unsigned int width = VectorType::width + kSparseIndexArrayWidth + 2 + 8;
  // ... Marshall, constructors (same pattern as StreamType) ...
};
```

The original `StreamType` (138 bits) becomes `SparseStreamType` (170 bits). This is a moderate width increase that does not change the SRAM word size — only the inter-module channel width.

Alternatively, to avoid a system-wide type change, the indices can be packed into the upper bits of the existing `StreamType.data` field when elements are only 8 bits wide. Each element would become 10 bits (8 value + 2 index), fitting in a widened `ScalarType`. This is the "every element carries 2 more bits" approach.

**Recommended approach:** Define a new `SparseScalarType = NVUINTW(kIntWordWidth + kSparseIndexWidth)` (10 bits) and a `SparseVectorType = nv_scvector<SparseScalarType, kVectorSize>` (160 bits). Use this as the StreamType data field for the sparse path. The index is extracted in PECore during MAC.

### 2. PECoreSpec.h — sparse configuration

**File:** `src/include/PECoreSpec.h`

Add to `PEConfig`:

```cpp
NVUINT2 sparse_n;  // runtime N value: 1, 2, or 4 (default 4 = dense)
```

Expose through `PEConfigWrite` / `PEConfigRead` at a spare bit position (e.g., bits [50:48]).

Add to `PEManager` or `PEConfig`:

```cpp
NVUINT8 num_output_vectors;  // = M/N, number of results per MAC pass (1, 2, or 4)
```

This tells PECore how many SCALE+OUT iterations to perform after each MAC accumulation.

### 3. Pruner — selection network (new module)

**File:** `src/Top/GBPartition/GBModule/Pruner/Pruner.h`

A **combinational inline function** (same style as Datapath — no SC_MODULE, no ports, header-only).

```
void Pruner(
    const spec::VectorType dense_in[kSparseM],   // S = M/N input vectors (at most M)
    int N,                                         // runtime sparsity level
    spec::SparseVectorType& sparse_out             // interleaved values + indices
);
```

**Implementation:** The CAS-based selection network already described in the README. For each M-group in each input vector:

1. Stages 1–2: compare-and-swap to find top-N elements and their within-group indices.
2. Interleave: place vector 0's N selected elements in slots 0..N-1, vector 1's in slots N..2N-1, etc.
3. Pack each element as `(index << kIntWordWidth) | value` into the `SparseScalarType`.

The Pruner is purely combinational and completes in one cycle. Its complexity is O(M log² M) comparators per group, with 4 groups per vector — well within timing for M=4.

**Testbench:** `src/Top/GBPartition/GBModule/Pruner/testbench.cpp` — feed random vectors, verify selected elements match a software top-N reference, verify interleaving order.

### 4. GBControl — sparse-aware streaming FSM (modify)

**File:** `src/Top/GBPartition/GBModule/GBControl/GBControl.h`

**Changes:**

a) **GBControlConfig** gets a new field:

```cpp
NVUINT2 sparse_n;  // 1, 2, or 4
```

b) **SEND state** — read S = M/N vectors from GBCore instead of 1:

Currently GBControl reads one vector per SEND→SEND2 cycle pair. For sparse mode, it must read S consecutive vectors (same timestep, consecutive vector indices), invoke the Pruner, and send one `SparseStreamType` to the PE.

New sub-states or a counter-based loop:

```
SEND_SPARSE:
  for v = 0 .. S-1:
    read dense_vec[v] from GBCore at (vector_index + v)
  invoke Pruner(dense_vec, N) → sparse_packed
  push SparseStreamType to data_out
```

The vector counter increments by S instead of 1, so `num_vector_1` (configured by host) accounts for the S-fold grouping: `num_vector_1_sparse = num_vector_1_dense / S`.

c) **RECV / write-back** — accept S results per computation:

PECore will push S output vectors per MAC pass. GBControl must write each back to GBCore at different addresses. The RECV loop count increases by S, or the timestep/vector addressing accounts for the extra outputs.

### 5. GBSend / DataBus — channel width update

**File:** `src/Top/DataBus/DataBus.h`

If using the "every element carries 2 more bits" approach, the `StreamType.data` field widens from `VectorType` (128 bits) to `SparseVectorType` (160 bits). The GBSend/GBRecv broadcast and crossbar modules are **parameterized on StreamType**, so they automatically accommodate the wider type without logic changes — only the channel width increases.

If instead using a separate `SparseStreamType`, the DataBus channels must be re-typed. The `ArbitratedCrossbar` in GBRecv is templated and adapts to the new width.

**Impact:** Minor — the DataBus modules are thin wrappers around MatchLib primitives that are parameterized on the message type.

### 6. PECore — sparse MAC accumulation and multi-output (modify)

**File:** `src/Top/PEPartition/PEModule/PECore/PECore.h`

This is the most substantial change. Key modifications:

#### a) Accumulator widening

Replace the single accumulator vector:

```cpp
// OLD:
spec::AccumVectorType accum_vector;  // [kNumVectorLanes]

// NEW:
spec::AccumScalarType accum_slots[spec::kNumVectorLanes][spec::kSparseM];  // [16][4]
```

#### b) Input index extraction

When reading from `input_mem`, extract the 2-bit index from each element's upper bits:

```cpp
spec::VectorType dp_input;
spec::SparseIndexType dp_index[spec::kVectorSize];
for (int j = 0; j < spec::kVectorSize; j++) {
  dp_input[j] = input_word[j] & 0xFF;          // lower 8 bits = value
  dp_index[j] = (input_word[j] >> 8) & 0x3;    // upper 2 bits = index
}
```

Alternatively, store indices in a separate small register file alongside `input_mem` to avoid widening the SRAM word. In this case, the indices arrive in the `SparseStreamType` and are written to an index register array during the IDLE state when streaming data from GB.

#### c) RunMac — call sparse Datapath and accumulate

```cpp
void RunMac() {
  if (state == MAC) {
    spec::AccumScalarType slot_out[spec::kNumVectorLanes][spec::kSparseM];
    Datapath(dp_in0, dp_input, dp_index, slot_out);  // existing sparse Datapath

    #pragma hls_unroll yes
    for (int i = 0; i < spec::kNumVectorLanes; i++) {
      #pragma hls_unroll yes
      for (int s = 0; s < spec::kSparseM; s++) {
        accum_slots[i][s] += slot_out[i][s];  // accumulate across input chunks
      }
    }
  }
}
```

#### d) RunScale — combine slots per vector, then scale

After the MAC loop completes, slots are combined based on `sparse_n`:

```
sparse_n = 4 (dense): result[0] = sum(slots 0..3)
sparse_n = 2:         result[0] = slot[0]+slot[1],  result[1] = slot[2]+slot[3]
sparse_n = 1:         result[v] = slot[v]  for v in 0..3
```

Introduce a **COMBINE** sub-state (or fold into SCALE) that iterates over the S = M/N output vectors:

```
for v = 0 .. S-1:
  for each lane i:
    combined = sum of accum_slots[i][v*N .. (v+1)*N - 1]
    act_port_reg[i] = clamp((combined * kAccumScale) >> kAccumShift)
  push act_port_reg to ActUnit   // one push per vector
```

This loop adds S × 2 cycles (SCALE + OUT per vector).

#### e) UpdateFSM — output loop

After SCALE, the FSM loops back S times for each interleaved vector before advancing to the next output_index:

```
MAC → COMBINE(v=0) → OUT(v=0) → COMBINE(v=1) → OUT(v=1) → ... → PRE (next output)
```

A new `sparse_output_counter` (0..S-1) tracks which interleaved vector is being emitted. When it reaches S-1, the FSM proceeds to PRE or IDLE as before.

#### f) Input buffer format

Two options:

- **Option A (wider word):** Change `spec::PE::Input::WordType` from `VectorType` (128b) to `SparseVectorType` (160b). The SRAM stores values + indices together. Simpler addressing but requires SRAM reconfiguration.

- **Option B (separate index register file):** Keep input_mem as-is (128b). Add a separate register array `SparseIndexType index_reg[kEntriesPerBank][kVectorSize]` that stores the indices when they arrive from the stream. During MAC, read both `input_mem` and `index_reg` at the same address. Avoids SRAM width change; the index storage is small (256 entries × 32 bits = 1 KB).

**Recommendation:** Option B. It minimizes changes to the existing SRAM infrastructure and keeps the index storage in registers (fast, no bank conflicts).

### 7. ActUnit — handle S× throughput (minor modify)

**File:** `src/Top/PEPartition/PEModule/ActUnit/ActUnit.h`

ActUnit already processes vectors one at a time in a micro-instruction loop. PECore will push S vectors per MAC pass instead of 1. The `INPE` instruction (opcode 3, "wait data from PE and store") receives one vector per invocation.

**Change needed:** The host must program ActUnit's `num_output` register to account for the S-fold increase:

```
num_output_act = num_output_pe × S
```

The ActUnit instruction sequence (INPE → activation → OUTGB) repeats `num_output_act` times. No structural hardware change is needed — only the host-side configuration.

The ActUnit's local buffer (`kEntriesPerBank = 32`) is sufficient because it processes and drains vectors as they arrive (INPE → process → OUTGB per vector).

### 8. PERVA / PEModule — pass-through (minimal change)

**File:** `src/Top/PEPartition/PEModule/PEModule.h`

If `StreamType` is widened, the channel types in PEModule must match. The `input_port` type changes from `StreamType` to `SparseStreamType`. PERVA routes AXI writes to PECore, which already handles the new config registers — no PERVA logic change.

### 9. Host-side configuration (software)

The AXI command sequence in `src/Top/axi_commands_test.csv` must be updated to:

1. Write `sparse_n` to PEConfig (new field).
2. Set `num_output` in PEConfig to account for the sparse output count.
3. Set `num_output` in ActConfig to `S × num_output_pe`.
4. Set `num_vector_1` in GBControlConfig to the sparse-aware count.

## Implementation order

| Phase | Module | Type | Effort | Status |
|-------|--------|------|--------|--------|
| 1 | `Spec.h` | Modify | Small | **Done** (sparse constants added) |
| 2 | `PECoreSpec.h` | Modify | Small | **Done** (sparse_n field in PEConfig, AXI bits 48-51) |
| 3 | `Pruner` | **New** | Medium | **Done** (CAS selection network, M=4 and M=8) |
| 4a | `Datapath` | Modify | Medium | **Done** (slot-level MAC with index muxing) |
| 4b | `PECore` | Modify | **Large** | **Done** (per-slot accumulators, index register file, multi-output FSM) |
| 5 | `GBControl` + `GBSpec.h` | Modify | Medium | **Done** (sparse-aware SEND FSM, Pruner integration, StreamType widened) |
| 6 | `DataBus` | Modify | Small | **Done** (no logic changes; testbench verifies GBSend/GBRecv with sparse StreamType) |
| 7 | `ActUnit` / `PEModule` | Modify | Small | **Done** (no RTL changes; host sets `num_output = num_output_pe × S`) |
| 8 | `Top` testbench + AXI commands | Modify | Medium | Pending |

### GBControl implementation notes (Phase 5)

- **StreamType widened**: Added `SparseIndexArrayType sparse_indices` (32 bits for M=4) to `StreamType` in Spec.h. Width 138→170 bits. All downstream modules (DataBus, GBModule, PEModule) adapt automatically via template parameterization.
- **GBControlConfig**: Added `sparse_n` field (bits 96-99) with `GetSparseS()` helper returning S=M/N. Default `kSparseM` (dense).
- **SEND FSM**: Reads S=M/N dense vectors from GBCore per pruned output. Uses `sparse_read_counter` (0..S-1) to loop SEND→SEND2 within each group. After all S vectors are buffered, invokes the Pruner inline, packs values+indices into `StreamType`, and sends. In dense mode (S=1), bypasses the Pruner and sends raw data with identity indices.
- **PECore IDLE**: Now extracts `sparse_indices` from incoming `StreamType` and writes to `sparse_index_mem` alongside the input data. AXI region 0x7 still supported for standalone testing.
- **Testbench**: Two-phase test: (1) Dense mode (N=4, S=1) — verifies passthrough with identity indices, (2) Sparse 2:4 (N=2, S=2) — verifies pruned+interleaved values and indices match software Pruner reference. 24/24 checks passed.

### PECore implementation notes (Phase 4b)

- **Accumulators**: Replaced single `AccumVectorType accum_vector` with per-slot `AccumScalarType accum_slots[kNumVectorLanes][kSparseM]`. Accumulation uses `+=` across input chunks (fixing a pre-existing `=` that only worked for num_input=1).
- **Index storage**: Added register file `sparse_index_mem[kEntriesPerBank]` (32 bits per entry for M=4). Written via AXI region 0x7. Initialized to identity pattern so dense mode works without explicit index writes.
- **Multi-output FSM**: After MAC, loops SCALE→OUT for S=M/N vectors using `sparse_output_counter`. RunScale combines the N consecutive slots belonging to each output vector.
- **Parameterization**: All code uses `spec::kSparseM`, `spec::kSparseIndexWidth`, `spec::kNumSparseGroups` — changing `kSparseM` to 8 in Spec.h would upgrade to M=8 support.
- **Testbench**: Verified with 2:4 sparsity (N=2, S=2). Exact bit-level match on all 32 output lanes across 2 output vectors, plus 20 AXI read/write round-trip checks.

### Pruner implementation notes (Phase 3)

- **CAS primitive**: `CAS(val_a, idx_a, val_b, idx_b)` — compare-and-swap that places the larger-valued element at position a, swapping both value and index together.
- **PruneGroup**: Applies the full CAS selection network to one M-group. For M=4: 3 stages (5 CAS ops). For M=8: 7 stages (21 CAS ops). Elements end up sorted descending; the first N positions hold the top-N.
- **Pruner**: Top-level function that prunes S=M/N dense vectors and interleaves results. For each vector, each M-group is independently pruned via PruneGroup. Interleaving assigns slot `s` to vector `s/N`, element `s%N` within each group — matching the Datapath's expected layout.
- **Testbench**: Two-part verification: (1) Standalone property checks (value/index correctness, top-N optimality, index uniqueness) across all sparsity modes, (2) Round-trip Pruner→Datapath test comparing combined slot sums against zero-padded dense matmul reference. M=4: 224/224 passed. M=8: 480/480 passed.

### DataBus implementation notes (Phase 6)

- **No RTL changes**: `GBSend` and `GBRecv` are templated on `spec::StreamType`. The widened StreamType (170 bits with `sparse_indices`) is handled automatically.
- **Testbench**: Replaced the compilation-only stub with a full testbench that instantiates `GBSend` and `GBRecv`, drives `StreamType` data with `sparse_indices` populated, and verifies broadcast (GBSend) and crossbar arbitration (GBRecv). 8/8 checks passed.

### ActUnit / PEModule implementation notes (Phase 7)

- **No RTL changes**: ActUnit processes `ActVectorType` vectors one-by-one and outputs `StreamType`. PEModule wires PECore, ActUnit, and PERVA using `StreamType`. Both compile and pass their existing testbenches unchanged.
- **Host-side requirement**: With N:M sparsity, PECore produces S=M/N output vectors per MAC pass instead of 1. ActUnit must be configured with `num_output = num_output_pe × S` so it processes all S vectors before signaling done. For example, 2:4 sparsity (S=2) requires doubling `num_output`, 1:4 sparsity (S=4) requires quadrupling it.