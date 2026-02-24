/* Integer MAC self-checking testbench */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <systemc.h>
#include <mc_scverify.h>
#include <match_scverify.h>
#include "Spec.h"
#include "Datapath.h"
#include <bitset>
#include <testbench/nvhls_rand.h>

CCS_MAIN (int argc, char *argv[]) {
  // Seed RNG
  nvhls::set_random_seed();
  srand(time(NULL));

  const int kTotalCols = spec::kNumVectorLanes * spec::kSparseFactor;

  // DUT containers
  spec::SparseVectorType dp_sparse_weight[kTotalCols];
  spec::SparseIndexVectorType dp_sparse_index[kTotalCols];
  spec::VectorType dp_input;
  spec::AccumVectorType dp_output[spec::kSparseFactor];

  // Reference containers (dense, with pruned elements zeroed)
  long long ref_weight[kTotalCols][spec::kVectorSize];
  long long ref_input[spec::kVectorSize];
  long long ref_output[kTotalCols];

  // Randomize weights and apply N:M sparsity
  for (int i = 0; i < kTotalCols; i++) {
    spec::ScalarType dense[spec::kVectorSize];
    for (int j = 0; j < spec::kVectorSize; j++) {
      dense[j] = nvhls::get_rand<spec::kIntWordWidth>();
    }

    // For each group of M elements, randomly keep N and zero the rest
    int s = 0;
    for (int g = 0; g < spec::kNumSparseGroups; g++) {
      bool keep[spec::kSparseM];
      for (int k = 0; k < spec::kSparseM; k++) keep[k] = false;
      int kept = 0;
      while (kept < spec::kSparseN) {
        int pos = rand() % spec::kSparseM;
        if (!keep[pos]) { keep[pos] = true; kept++; }
      }

      for (int k = 0; k < spec::kSparseM; k++) {
        int full_idx = g * spec::kSparseM + k;
        if (keep[k]) {
          dp_sparse_weight[i][s] = dense[full_idx];
          dp_sparse_index[i][s] = k;
          s++;
        } else {
          dense[full_idx] = 0;
        }
      }
    }

    for (int j = 0; j < spec::kVectorSize; j++) {
      ref_weight[i][j] = (long long) dense[j];
    }
  }

  // Randomize inputs
  for (int i = 0; i < spec::kVectorSize; i++) {
    dp_input[i] = nvhls::get_rand<spec::kIntWordWidth>();
    ref_input[i] = (long long) dp_input[i];
  }

  // Compute reference outputs (dense dot product with pruned weights)
  for (int i = 0; i < kTotalCols; i++) {
    long long acc = 0;
    for (int j = 0; j < spec::kVectorSize; j++) {
      acc += ref_weight[i][j] * ref_input[j];
    }
    ref_output[i] = acc;
  }

  // Run DUT
  CCS_DESIGN(Datapath)(dp_sparse_weight, dp_sparse_index, dp_input, dp_output);

  // Compare — dp_output[c][i] corresponds to weight column i*kSparseFactor+c
  int total_tests = kTotalCols;
  int failures = 0;

  cout << endl << "Col\tDUT Output\tRef Output\tStatus" << endl;
  for (int c = 0; c < spec::kSparseFactor; c++) {
    for (int i = 0; i < spec::kNumVectorLanes; i++) {
      int col = i * spec::kSparseFactor + c;
      long long dut_val = (long long) dp_output[c][i];
      bool pass = (dut_val == ref_output[col]);
      if (!pass) failures++;
      cout << col << "\t" << dut_val << "\t\t" << ref_output[col]
           << "\t\t" << (pass ? "PASS" : "FAIL") << endl;
    }
  }

  // Summary
  cout << "\n====================================" << endl;
  cout << "Test Summary: " << (total_tests - failures) << "/"
       << total_tests << " passed." << endl;
  if (failures > 0) {
    cout << "FAILURE: " << failures << " mismatches detected." << endl;
    CCS_RETURN(1);
  } else {
    cout << "SUCCESS: All outputs match reference." << endl;
    CCS_RETURN(0);
  }
}
