# CS217 Neural Network Accelerator — Architecture Reference

This document describes the full hardware accelerator designed across Labs 0–4 of CS217. It covers every module in the `src/` hierarchy, what it does, how modules communicate, and how each is tested.

---

## Table of Contents

- [System Overview](#system-overview)
- [Module Hierarchy](#module-hierarchy)
- [Data Types and Specifications](#data-types-and-specifications)
- [Module Descriptions](#module-descriptions)
  - [Top](#top)
  - [AxiSplitter](#axisplitter)
  - [GBPartition](#gbpartition)
    - [GBModule](#gbmodule)
      - [GBCore](#gbcore)
      - [GBControl](#gbcontrol)
      - [NMP (Near Memory Processor)](#nmp-near-memory-processor)
  - [PEPartition](#pepartition)
    - [PEModule](#pemodule)
      - [PECore](#pecore)
        - [Datapath](#datapath)
      - [ActUnit](#actunit)
        - [PPU (Post-Processing Unit)](#ppu-post-processing-unit)
  - [DataBus](#databus)
    - [GBSend](#gbsend)
    - [GBRecv](#gbrecv)
    - [PEStart](#pestart)
    - [PEDone](#pedone)
  - [Interrupt](#interrupt)
- [Communication and Data Flow](#communication-and-data-flow)
  - [AXI Infrastructure](#axi-infrastructure)
  - [Control Flow](#control-flow)
  - [Data Flow](#data-flow)
- [Testing Strategy](#testing-strategy)
  - [Lab 0 — Counter (Getting Started)](#lab-0--counter-getting-started)
  - [Lab 1 — PECore and Datapath](#lab-1--pecore-and-datapath)
  - [Lab 2 — ActUnit / PPU](#lab-2--actunit--ppu)
  - [Lab 3 — GBModule (GBCore + NMP)](#lab-3--gbmodule-gbcore--nmp)
  - [Lab 4 — Full System Integration](#lab-4--full-system-integration)
- [Key Design Parameters](#key-design-parameters)
- [File Map](#file-map)

---

## System Overview

The accelerator is a **MAGNet-inspired** (Modular Accelerator Generator for Neural Networks) hardware system targeting AWS F2 FPGAs. It performs neural-network inference operations — matrix-vector multiply-accumulate (MAC), activation functions (Tanh, ReLU, SiLU, GELU), and normalization (RMSNorm, Softmax) — in a dataflow architecture with a shared Global Buffer and one or more Processing Elements.

The design is written in **SystemC** using the **MatchLib/Connections** library for ready-valid communication, synthesized to RTL via **Catapult HLS**, and implemented on **AWS F2** FPGAs through Vivado.

---

## Module Hierarchy

```
Top
├── AxiSplitter                         [AXI4 address-based routing]
│
├── GBPartition                         [Global Buffer side]
│   ├── SubordinateToRVA                [AXI4 → Ready-Valid-Ack bridge]
│   └── GBModule
│       ├── GBCore                      [SRAM global buffer, 1MB]
│       │   └── ArbitratedScratchpadDP  [Multi-banked SRAM]
│       ├── GBControl                   [GB↔PE streaming FSM]
│       └── NMP                         [Near Memory Processor: RMSNorm, Softmax]
│
├── PEPartition[0..kNumPE-1]           [Processing Element side]
│   ├── SubordinateToRVA                [AXI4 → Ready-Valid-Ack bridge]
│   └── PEModule
│       ├── PERVA                       [RVA address decoder/router]
│       ├── PECore                      [MAC engine + weight/input buffers]
│       │   ├── ArbitratedScratchpadDP  [Weight buffer SRAM]
│       │   ├── ArbitratedScratchpadDP  [Input buffer SRAM]
│       │   └── Datapath                [Vector MAC computation]
│       └── ActUnit                     [Activation function unit]
│           ├── ArbitratedScratchpadDP  [Activation buffer SRAM]
│           └── PPU                     [Tanh / ReLU / SiLU / GELU kernels]
│
├── DataBus
│   ├── GBSend                          [Broadcast GB→PEs]
│   ├── GBRecv                          [Arbitrated crossbar PEs→GB]
│   ├── PEStart                         [Broadcast start signal to all PEs]
│   └── PEDone                          [Aggregate done signals from all PEs]
│
└── Interrupt                           [IRQ output to host]
```

---

## Data Types and Specifications

Defined in `src/include/Spec.h`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `kIntWordWidth` | 8 | Weight/activation data width (bits) |
| `kVectorSize` | 16 | Elements per vector (SRAM word width = 128 bits) |
| `kNumVectorLanes` | 16 | Parallel MAC lanes in PECore |
| `kNumPE` | 1 | Number of Processing Elements |
| `kActWordWidth` | 16 | Activation unit register width (bits) |
| `kActNumFrac` | 12 | Fractional bits for activation fixed-point |
| `kAccumScale` | 167 | Scale factor for post-MAC requantization |
| `kAccumShift` | 11 | Right-shift for post-MAC requantization |

| Type | Definition | Width |
|------|-----------|-------|
| `ScalarType` | `NVUINT(8)` | 8 bits |
| `VectorType` | `nv_scvector<ScalarType, 16>` | 128 bits |
| `AccumScalarType` | `NVINT(23)` | 23 bits (2×8+16−1) |
| `ActScalarType` | `NVINT(16)` | 16 bits |
| `StreamType` | `{data: VectorType, index: 2b, logical_addr: 8b}` | 138 bits |

AXI configuration (`src/include/AxiSpec.h`): 128-bit data bus, 32-bit address, 10-bit ID.

---

## Module Descriptions

### Top

**File:** `src/Top/Top.h`

The top-level module that wires everything together. It exposes an AXI4 subordinate interface (read + write) to the host and an interrupt output. Internally it instantiates:

- One `GBPartition`
- `kNumPE` instances of `PEPartition`
- One `AxiSplitter` to route host AXI transactions
- The `DataBus` modules (`GBSend`, `GBRecv`, `PEStart`, `PEDone`)
- An `Interrupt` module

**Address map** (configured via `WriteAxiSplitterConfig`):

| Address Range | Target |
|---------------|--------|
| `0x33000000 – 0x33FFFFFF` | GBPartition |
| `0x33i00000 – 0x33iFFFFFF` | PEPartition[i] (1 ≤ i ≤ kNumPE) |

---

### AxiSplitter

**File:** `axi/AxiSplitter.h` (MatchLib)

A parameterized AXI4 interconnect that demultiplexes AXI transactions from one manager port to `kNumPE + 1` subordinate ports based on configurable address bounds. Each subordinate port connects to either the GBPartition or a PEPartition.

---

### GBPartition

**File:** `src/Top/GBPartition/GBPartition.h`

Wraps the `GBModule` with an AXI-to-RVA (Ready-Valid-Ack) bridge (`SubordinateToRVA`). This bridge converts standard AXI4 transactions into a simpler internal protocol used by all sub-modules.

**Ports:**

| Port | Direction | Type | Description |
|------|-----------|------|-------------|
| `if_axi_rd/wr` | In | AXI4 | Host AXI interface |
| `data_in` | In | StreamType | Data from PEs (via GBRecv) |
| `pe_done` | In | bool | Aggregated PE done signal |
| `data_out` | Out | StreamType | Data to PEs (via GBSend) |
| `pe_start` | Out | bool | Start signal for PEs |
| `gb_done` | Out | bool | GB operation complete (triggers interrupt) |

---

#### GBModule

**File:** `src/Top/GBPartition/GBModule/GBModule.h`

Central coordination module containing three sub-modules. It includes an RVA address decoder (`RVAInRun`) that routes incoming RVA requests:

| RVA Address Prefix | Target |
|--------------------|--------|
| `0x3`, `0x4`, `0x5` | GBCore (SRAM config/access) |
| `0xC` | NMP (configuration) |
| `0x7` | GBControl (configuration) |
| `0x0` | Start trigger |

---

##### GBCore

**File:** `src/Top/GBPartition/GBModule/GBCore/GBCore.h`

The SRAM-based global buffer using MatchLib's `ArbitratedScratchpadDP`. Stores weights and activations shared across PEs and the NMP.

**Specifications:**
- **Capacity:** 1 MB (16 banks × 4096 entries/bank × 128 bits/entry)
- **Ports:** 16 read ports, 1 write port
- **Word type:** `VectorType` (128-bit vector of 16 × 8-bit elements)

**Access modes:**
- AXI-initiated reads/writes (host loads data into SRAM)
- NMP-initiated reads/writes (for normalization operations)
- GBControl-initiated reads/writes (for PE data streaming)

Arbitration is handled internally by the scratchpad when multiple requestors (NMP, GBControl, AXI) contend for access.

---

##### GBControl

**File:** `src/Top/GBPartition/GBModule/GBControl/GBControl.h`

Manages the data transfer FSM between the Global Buffer and Processing Elements. Reads data from GBCore's SRAM and streams it to PEs via the `data_out` port (GBSend), and receives computed results from PEs via the `data_in` port (GBRecv) and writes them back to SRAM.

**FSM States:**

```
IDLE → SEND → SEND2 → START → RECV → SENDBACK → SENDBACK2 → NEXT → (loop or IDLE)
```

| State | Action |
|-------|--------|
| `IDLE` | Wait for start trigger from AXI configuration |
| `SEND/SEND2` | Read data from GBCore SRAM and stream to PEs |
| `START` | Assert `pe_start` to begin PE computation |
| `RECV` | Wait for `pe_done` and receive results from PEs |
| `SENDBACK/SENDBACK2` | Write PE results back into GBCore SRAM |
| `NEXT` | Advance counters, loop or finish |

---

##### NMP (Near Memory Processor)

**File:** `src/Top/GBPartition/GBModule/NMP/NMP.h`

Performs in-place vector normalization on data stored in the GBCore. Co-located near the SRAM to minimize data movement energy and latency.

**Supported Operations:**

| Mode | Operation | Description |
|------|-----------|-------------|
| 0 | RMSNorm | Root Mean Square Normalization |
| 1 | Softmax | Numerically-stable Softmax |

**Data types:** Input/output in FP8 (`AdpType`), intermediate computation in higher-precision fixed-point (`FixedType`, `AccumType`).

**FSM States:**

```
IDLE → PRE → READ → [RMS_SUMSQ → RMS_SQRT → RMS_NORM] or
                      [SOFTMAX_MAX → SOFTMAX_EXP → SOFTMAX_SUM → SOFTMAX_NORM]
     → WRITE → NEXT → (loop or FIN)
```

**RMSNorm implementation:**

$$\text{RMSNorm}(x_i) = x_i \times \frac{1}{\sqrt{\frac{1}{n}\sum x_i^2 + \epsilon}}$$

Computed as: accumulate sum of squares → compute reciprocal of RMS → multiply each element.

**Softmax implementation (numerically stable):**

$$\text{Softmax}(x_i) = \frac{e^{x_i - \max(\mathbf{x})}}{\sum e^{x_j - \max(\mathbf{x})}}$$

Computed as: find max → subtract max and exponentiate → sum exponentials → multiply each by reciprocal of sum.

---

### PEPartition

**File:** `src/Top/PEPartition/PEPartition.h`

Wraps the `PEModule` with a `SubordinateToRVA` bridge, similar to GBPartition.

**Ports:**

| Port | Direction | Type | Description |
|------|-----------|------|-------------|
| `if_axi_rd/wr` | In | AXI4 | Host AXI interface |
| `input_port` | In | StreamType | Input data from GB (via GBSend) |
| `start` | In | bool | Start trigger from GB |
| `output_port` | Out | StreamType | Output data to GB (via GBRecv) |
| `done` | Out | bool | Computation complete |

---

#### PEModule

**File:** `src/Top/PEPartition/PEModule/PEModule.h`

The top-level PE block containing three sub-modules:

1. **PERVA** — RVA address decoder that routes configuration requests to PECore or ActUnit and decodes the start trigger.
2. **PECore** — The MAC computation engine.
3. **ActUnit** — The activation function unit.

**PERVA address decoding:**

| Address Prefix | Target |
|----------------|--------|
| `0x3`, `0x4`–`0x6` | PECore (weight/input buffer config) |
| `0x8`–`0x9`, `0xE`, `0xF` | ActUnit (activation config) |
| Start trigger | PECore start |

Data flows: `input_port → PECore → ActUnit → output_port`.

---

##### PECore

**File:** `src/Top/PEPartition/PEModule/PECore/PECore.h`

The matrix-vector multiply-accumulate engine. Contains on-chip weight and input buffers (both `ArbitratedScratchpadDP`) and the vector MAC datapath.

**FSM States:**

```
IDLE → PRE → MAC → SCALE → OUT → (loop or IDLE)
```

| State | Action |
|-------|--------|
| `IDLE` | Wait for start signal; load configuration |
| `PRE` | Prepare buffer addresses, fetch data |
| `MAC` | Execute vector MAC via Datapath (`kNumVectorLanes` parallel lanes) |
| `SCALE` | Requantize: `(accumulator × kAccumScale) >> kAccumShift` |
| `OUT` | Push result to ActUnit |

**Key design feature:** Input activation is **broadcast** across all MAC lanes — one input value is simultaneously multiplied by `kNumVectorLanes` different weights, maximizing data reuse.

---

###### Datapath

**File:** `src/Top/PEPartition/PEModule/PECore/Datapath/Datapath.h`

Pure combinational computation functions (no state or ports — header-only inline functions):

- **`ProductSum(weight_vector, input_vector)`** — Dot product of two vectors.
- **`Datapath(weights, inputs)`** — 16-lane parallel vector MAC producing an accumulation vector.

---

##### ActUnit

**File:** `src/Top/PEPartition/PEModule/ActUnit/ActUnit.h`

Manages activation computation and data movement between PECore and the GBPartition. Contains a local SRAM buffer (`ArbitratedScratchpadDP`) for staging data.

**Instruction set:**

| Instruction | Description |
|-------------|-------------|
| `LOAD` | Load data from external source into local buffer |
| `STORE` | Store data from local buffer to external |
| `INPE` | Receive data from PECore into local buffer |
| `OUTGB` | Send data from local buffer to GB |
| `COPY` | Copy data within local buffer |
| `TANH` | Apply Tanh activation |
| `RELU` | Apply ReLU activation |
| `SILU` | Apply SiLU activation |
| `GELU` | Apply GELU activation |

The ActUnit decodes a sequence of micro-instructions programmed via AXI to orchestrate data flow and activation computation.

---

###### PPU (Post-Processing Unit)

**File:** `src/include/PPU.h`

Combinational activation function kernels, each operating on a full `ActVectorType` (16 lanes in parallel). Three implementations were explored in Lab 2:

| Implementation | File | Method |
|----------------|------|--------|
| `PPU` (ac_math) | `PPU/PPU.h` | Catapult `ac_math` library functions |
| `PPUPwl` | `PPUPwl/PPU.h` | Piece-wise linear approximation |
| `PPUTaylor` | `PPUTaylor/PPU.h` | 3rd-degree Taylor series approximation |

**Functions:**
- `Tanh(in, out)` — Hyperbolic tangent via `ac_math::ac_tanh_pwl`
- `Relu(in, out)` — `max(0, x)`
- `Silu(in, out)` — `x × sigmoid(x)` via `ac_math::ac_sigmoid_pwl`
- `Gelu(in, out)` — `x × sigmoid(1.702 × x)` (approximation)

---

### DataBus

**File:** `src/Top/DataBus/DataBus.h`

Four modules that form the interconnect between the GBPartition and all PEPartitions.

#### GBSend

**Purpose:** Broadcasts data from the GBPartition to all PEs.

**Behavior:** Pops a `StreamType` from `gb_output`, then pushes a copy to each `pe_inputs[i]` simultaneously. Uses `OutBuffered` ports to avoid backpressure from individual PEs blocking the broadcast.

#### GBRecv

**Purpose:** Collects results from all PEs back to the GBPartition.

**Behavior:** Uses MatchLib's `ArbitratedCrossbar` with `kNumPE` input ports and 1 output port. Arbitrates among PE outputs and forwards them to the GB.

#### PEStart

**Purpose:** Distributes a single `start` trigger from GBControl to all PEs.

**Behavior:** On receiving `all_pe_start`, waits `kSendDelay` (10) cycles, then pushes `start` to all `pe_start_array[i]`.

#### PEDone

**Purpose:** Aggregates `done` signals from all PEs into a single `all_pe_done`.

**Behavior:** Monitors `pe_done_array[i]` with non-blocking pops. When all PEs have asserted done (bitwise AND of `done_indicator`), waits `kSendDelay` cycles, then pushes `all_pe_done`.

---

### Interrupt

**File:** `src/Top/Top.h` (defined inline)

Drives the `interrupt` output to the host for `IRQ_LENGTH` (10) clock cycles when triggered by the `gb_done` signal.

---

## Communication and Data Flow

### AXI Infrastructure

```
Host (CPU)
    │
    │  AXI4 (128-bit data, 32-bit addr)
    ▼
┌─────────────┐
│ AxiSplitter │ ── routes by address range
└──┬──────┬───┘
   │      │
   ▼      ▼
┌──────┐ ┌────────────────┐
│ GB   │ │ PE[0..kNumPE-1]│
│ RVA  │ │ RVA            │
└──┬───┘ └──┬─────────────┘
   │        │
   ▼        ▼
  GBModule  PEModule
```

Each partition has a `SubordinateToRVA` bridge that converts AXI4 to a simpler Ready-Valid-Ack (RVA) protocol with 128-bit data and 24-bit addresses.

### Control Flow

```
Host writes start cmd via AXI
        │
        ▼
   GBModule (RVAInRun decodes addr 0x0 as start)
        │
        ▼
   GBControl FSM
        │
        ├──► data_out → GBSend → broadcast to all PEs
        │
        ├──► pe_start → PEStart → broadcast start to all PEs
        │
        │  (PEs compute MAC + activation)
        │
        ├──◄ pe_done ← PEDone ← aggregated from all PEs
        │
        ├──◄ data_in ← GBRecv ← arbitrated from PE outputs
        │
        ▼
   GBControl writes results back to GBCore SRAM
        │
        ▼
   gb_done → Interrupt → host IRQ
```

### Data Flow

The end-to-end pipeline for a neural network layer:

```
1. Host loads weights into PECore buffers via AXI
2. Host loads activations into GBCore SRAM via AXI
3. Host triggers computation

4. GBControl reads input activations from GBCore SRAM
5. GBSend broadcasts activations to all PEs
6. PECore performs MAC: output = Σ(weight × input), then scales
7. PECore pushes accumulator results to ActUnit
8. ActUnit applies activation function (Tanh/ReLU/SiLU/GELU)
9. ActUnit pushes output activations to GBRecv
10. GBRecv arbitrates PE outputs and forwards to GBControl
11. GBControl writes results back to GBCore SRAM

12. (Optional) NMP performs in-place RMSNorm or Softmax on SRAM data

13. Host reads results from GBCore SRAM via AXI
14. Interrupt signals completion
```

---

## Testing Strategy

Each module is tested at multiple levels:
1. **SystemC simulation** — functional verification via C++ testbenches
2. **RTL simulation** — post-HLS RTL simulated against the same testbench via Synopsys VCS
3. **AWS F2 hardware simulation** — RTL co-simulated in the FPGA shell environment
4. **FPGA on-hardware test** — actual FPGA execution with host-side C test program

### Lab 0 — Counter (Getting Started)

A simple counter module to learn the flow. Not part of the final accelerator.

| Level | Command | Verification |
|-------|---------|-------------|
| SystemC | `make run` in `src/counter_top/` | "Test PASSED" |
| RTL | `make hls` in `hls/counter_top/` | "Test PASSED" |
| F2 HW Sim | `make hw_sim` in AWS design_top | "PASS" |
| FPGA | `make run_fpga_test` on F2 | "TEST PASSED" |

---

### Lab 1 — PECore and Datapath

Tests the MAC engine with varying `kIntWordWidth`, `kVectorSize`, `kNumVectorLanes`.

| Level | Command | Verification |
|-------|---------|-------------|
| Datapath unit | `make run` in `src/PECore/Datapath/` | Pass |
| PECore unit | `make run` in `src/PECore/` | Difference < 0.2% |
| All param combos | `python3 test.py --action systemc_sim` | Summary table |
| RTL (all) | `python3 test.py --action rtl_sim` | Area + functional pass |
| F2 HW Sim | `python3 test.py` in `design_top/` | Cycle counts |
| FPGA | `make run_fpga_test` on F2 | Data/compute cycle comparison |

---

### Lab 2 — ActUnit / PPU

Tests three activation function implementations across Tanh, ReLU, SiLU, GELU.

| Level | Command | Verification |
|-------|---------|-------------|
| PPU (ac_math) | `make run` in `src/ActUnit/` (after `cp PPU/PPU.h ../include/`) | % diff < 5%, MSE < 1% |
| PPUPwl | Same with `PPUPwl/PPU.h` | % diff < 5%, MSE < 1% |
| PPUTaylor | Same with `PPUTaylor/PPU.h` | % diff < 5%, MSE < 1% |
| All param combos | `python3 test.py --action systemc_sim` | Summary table |
| RTL (all) | `python3 test.py --action rtl_sim` | Area + functional pass |
| F2 HW Sim | `python3 test.py` in `design_top/` | Cycle counts |
| FPGA | `make run_fpga_test` on F2 | Accuracy check |

---

### Lab 3 — GBModule (GBCore + NMP)

Tests SRAM access patterns and normalization operations.

| Level | Command | Verification |
|-------|---------|-------------|
| GBCore unit | `make` in `src/GBModule/GBCore/` | Read/write SRAM tests pass |
| NMP unit | `make` in `src/GBModule/NMP/` | Abs tol < 0.5, % tol < 10% |
| GBModule integration | `make` in `src/GBModule/` | AXI R/W, Softmax, RMSNorm pass |
| RTL | `make` in `hls/GBModule/` | Post-HLS pass |
| F2 HW Sim | `make hw_sim` in `design_top/` | Pass |
| FPGA | `make run_fpga_test` on F2 | Pass |

---

### Lab 4 — Full System Integration

Tests the complete accelerator with all modules wired together.

| Level | Command | Verification |
|-------|---------|-------------|
| PEModule | `make` in `src/Top/PEPartition/PEModule/` | Pass |
| PEPartition | `make` in `src/Top/PEPartition/` | Pass |
| GBModule | `make` in `src/Top/GBPartition/GBModule/` | Pass |
| GBPartition | `make` in `src/Top/GBPartition/` | Pass |
| Top integration | `make` in `src/Top/` | AXI command CSV test |
| Full sanity | `python3 test.py --action systemc_sim` | All pass |
| RTL (hierarchical) | `python3 test.py --action rtl_sim` (~2 hrs) | All pass |
| F2 HW Sim | `make hw_sim` in `design_top/` | Pass |
| FPGA | `make run_fpga_test` on F2 | Timing analysis |

The top-level SystemC test is driven by `src/Top/axi_commands_test.csv`, which contains a sequence of AXI read/write transactions that configure the PE weights, load input activations, trigger computation, and verify results. Writes of `0xDEADBEEF` act as NOP instructions.

---

## Key Design Parameters

| Parameter | Default | Explored in |
|-----------|---------|------------|
| `kIntWordWidth` | 8 | Lab 1 (8, 16) |
| `kVectorSize` | 16 | Lab 1 (8, 16) |
| `kNumVectorLanes` | 16 | Lab 1 (8, 16) |
| `kActWordWidth` | 16 | Lab 2 |
| `kNumPE` | 1 | Lab 4 |
| PPU implementation | ac_math | Lab 2 (ac_math, PWL, Taylor) |
| NMP mode | 0/1 | Lab 3 (RMSNorm, Softmax) |
| Clock frequency | 250 MHz | Lab 4 (timing analysis) |

---

## File Map

```
src/
├── include/
│   ├── Spec.h              Global data types, vector sizes, PE count
│   ├── AxiSpec.h            AXI4 config, SubordinateToRVA, AxiSplitter typedefs
│   ├── PECoreSpec.h         PECore buffer params, PEManager, PEConfig
│   ├── ActUnitSpec.h        ActUnit SRAM config, instruction encoding
│   ├── GBSpec.h             GBCore SRAM params, DataReq/DataRsp, GBControlConfig
│   ├── NMPSpec.h            NMP fixed-point types, NMPConfig
│   ├── PPU.h                Activation function kernels (Tanh, ReLU, SiLU, GELU)
│   └── helper.h             Testbench utilities
│
├── Top/
│   ├── Top.h                Top-level accelerator module
│   ├── testbench.cpp        Top-level AXI-driven testbench
│   ├── axi_commands_test.csv  AXI command sequence for integration test
│   │
│   ├── DataBus/
│   │   └── DataBus.h        GBSend, GBRecv, PEStart, PEDone
│   │
│   ├── GBPartition/
│   │   ├── GBPartition.h    AXI-to-RVA + GBModule wrapper
│   │   └── GBModule/
│   │       ├── GBModule.h   GBCore + GBControl + NMP integration
│   │       ├── GBCore/
│   │       │   └── GBCore.h Multi-banked SRAM global buffer
│   │       ├── GBControl/
│   │       │   └── GBControl.h  GB↔PE streaming FSM
│   │       └── NMP/
│   │           └── NMP.h    RMSNorm and Softmax processor
│   │
│   └── PEPartition/
│       ├── PEPartition.h    AXI-to-RVA + PEModule wrapper
│       └── PEModule/
│           ├── PEModule.h   PERVA + PECore + ActUnit integration
│           ├── PECore/
│           │   ├── PECore.h MAC engine with weight/input buffers
│           │   └── Datapath/
│           │       └── Datapath.h  Vector MAC computation
│           └── ActUnit/
│               └── ActUnit.h  Activation instruction sequencer + PPU
```
