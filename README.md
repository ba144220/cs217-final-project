# CS217 Final Project: Acceleration of spMM for pruned Neural Networks

# Run and setup

```bash
# launch the cad environment
/farmshare/home/classes/ee/admin/software/bin/rhel8.sh
source setup.csh
```

# Milestone 1: M:N Sparse Pattern Weight Pruning

## Column sparsed matrix format

Each element in the sparsed matrix is a tuple of (value, index of the column group).

For example, for a column of a dense weight matrix, the elements are:
[1.0, 0.1, 0.1, 1.0, 0.1, 0.5, 0.6, 0.1]. After 2:4 sparse pruning, the elements are:
[
  (1.0, 0), // index 0 is the first group of the column
  (1.0, 3), // index 3 is the fourth group of the column
  (0.5, 1), // index 1 is the second group of the column
  (0.6, 2), // index 2 is the third group of the column
]

When multiplying with a activation column:
[0.8, 0.3, 0.9, 0.1, 0.5, 0.3, 0.7, 0.6],

The datapath should select the indices in the activation column that are not pruned, and multiply the corresponding values in the weight column:
- selected activation values: [0.8, 0.1, 0.3, 0.7]
- pruned weight values: [1.0, 1.0, 0.5, 0.6]
The result should be: 
0.8 * 1.0 + 0.1 * 1.0 + 0.3 * 0.5 + 0.7 * 0.6 = 1.47

## Implementation details

- **Parameters** (`src/include/Spec.h`): `kSparseN` (non-zeros per group), `kSparseM` (group size). Derived: `kNumSparseGroups = kVectorSize / kSparseM`, `kSparseLen = kNumSparseGroups * kSparseN`, `kSparseIndexWidth = ceil(log2(M))` so index bit width is fixed by M.
- **Datapath** (`src/.../PECore/Datapath/Datapath.h`): Sparse gather-MAC: per lane, `kSparseLen` (value, index) pairs; each index selects the activation within its group. Inner loop unroll count is `kSparseLen` (i.e. N/M of the dense `kVectorSize`).
- **Weight SRAM packing** (one 128-bit word per lane): Values in elements `0 .. kSparseLen-1` (first 64 bits when kSparseLen ≤ 8). Indices packed in bits `64 .. 64 + kSparseLen * kSparseIndexWidth - 1`; index bit width is driven by M, so changing M in Spec.h automatically changes pack/unpack.
- **PECore** (`PECore.h`): RunMac unpacks each weight word into `SparseVectorType` (vals) and `SparseIndexVectorType` (idxs) via bit extraction at `64 + j * kSparseIndexWidth`, then calls the sparse Datapath. Testbench packs the same layout for writes and computes expected output with the same sparse dot and scale.

## When this can fail (constraints)

Currently, we save the weight values and indices in the same word. The weight values are stored in the first 64 bits, and the indices are stored in the last 64 bits. So if the weight values are more than 8, the indices will be overwritten. The default setting of `kVectorSize` is 16, that means `kSparseN/kSparseM` should be less or equal to 1/2 to make sure the indices are not overwritten.

For example, `2:4`, `3:16`, `7:16`, `8:16` are valid, but `3:4`, `9:16`, `6:8` are invalid.