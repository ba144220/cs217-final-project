# CS217 Final Project: Acceleration of spMM for pruned Neural Networks

# Run and setup

```bash
# launch the cad environment
/farmshare/home/classes/ee/admin/software/bin/rhel8.sh
source setup.csh
```

# Milestone 1: 2:4 Sparse Pattern Weight Pruning

## Column sparsed matrix format

Each element in the sparsed matrix is a tuple of (value, column index).
