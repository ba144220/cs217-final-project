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

## Implementation

We will keep the same number of MAC units:
```c
const int kNumMACUnits = 16;
const int kSparseN = 2; // 2:4 sparse pruning
const int kSparseM = 4;
const int kSparseFactor = kSparseM / kSparseN; // 2 in this case
const int kVectorSize = 16;
```

In this case, `ProductSum` will process two consecutive columns at a time becuase one column only has 8 valid (non-pruned) elements.
