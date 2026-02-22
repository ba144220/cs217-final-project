/* M:N sparse weight pruning datapath testbench */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <systemc.h>
#include <mc_scverify.h>
#include <match_scverify.h>
#include "Spec.h"
#include "Datapath.h"
#include <testbench/nvhls_rand.h>

using namespace spec;

// Reference: compute dot from sparse (vals, idxs) and dense activation
static AccumScalarType ref_sparse_dot(const SparseVectorType& vals,
                                      const SparseIndexVectorType& idxs,
                                      const VectorType& act) {
  AccumScalarType acc = 0;
  for (int j = 0; j < kSparseLen; j++) {
    int group = j / kSparseN;
    int act_idx = group * kSparseM + (int)idxs[j];
    acc += (AccumScalarType)vals[j] * (AccumScalarType)act[act_idx];
  }
  return acc;
}

CCS_MAIN(int argc, char* argv[]) {
  nvhls::set_random_seed();
  srand(time(NULL));

  SparseVectorType dp_weight_vals[kNumVectorLanes];
  SparseIndexVectorType dp_weight_idxs[kNumVectorLanes];
  VectorType dp_input;
  AccumVectorType dp_output;

  int failures = 0;

  // ---- Case 1: Simple repeating pattern (2:4, keep positions 0 and 2 in each group) ----
  // Weights: group 0 (1,0,1,0), group 1 (1,0,1,0), ...  -> sparse (1,0),(1,2) per group
  // Activation: [1,0,1,0, 1,0,1,0, ...] so selected acts = 1,1,1,1,... -> dot = 4 groups * 2 = 8
  for (int lane = 0; lane < kNumVectorLanes; lane++) {
    for (int g = 0; g < kNumSparseGroups; g++) {
      dp_weight_vals[lane][g * kSparseN + 0] = 1;
      dp_weight_idxs[lane][g * kSparseN + 0] = 0;
      dp_weight_vals[lane][g * kSparseN + 1] = 1;
      dp_weight_idxs[lane][g * kSparseN + 1] = 2;
    }
  }
  for (int i = 0; i < kVectorSize; i++)
    dp_input[i] = (i % 2 == 0) ? 1 : 0;

  CCS_DESIGN(Datapath)(dp_weight_vals, dp_weight_idxs, dp_input, dp_output);

  AccumScalarType expected_simple = kNumSparseGroups * kSparseN * 1 * 1;  // 8 for 2:4, 16 el
  for (int i = 0; i < kNumVectorLanes; i++) {
    if (dp_output[i] != expected_simple) {
      failures++;
      cout << "Simple case lane " << i << " DUT=" << dp_output[i] << " ref=" << expected_simple << " FAIL\n";
    }
  }

  // ---- Cases 2–4: Random sparse pattern and values ----
  for (int trial = 0; trial < 3; trial++) {
    for (int lane = 0; lane < kNumVectorLanes; lane++) {
      for (int g = 0; g < kNumSparseGroups; g++) {
        // N distinct indices in [0, M-1] per group (simple: pick first N)
        for (int k = 0; k < kSparseN; k++) {
          dp_weight_idxs[lane][g * kSparseN + k] = k;
          dp_weight_vals[lane][g * kSparseN + k] = nvhls::get_rand<kIntWordWidth>();
        }
      }
    }
    for (int i = 0; i < kVectorSize; i++)
      dp_input[i] = nvhls::get_rand<kIntWordWidth>();

    CCS_DESIGN(Datapath)(dp_weight_vals, dp_weight_idxs, dp_input, dp_output);

    for (int i = 0; i < kNumVectorLanes; i++) {
      AccumScalarType ref = ref_sparse_dot(dp_weight_vals[i], dp_weight_idxs[i], dp_input);
      if (dp_output[i] != ref) {
        failures++;
        cout << "Random case " << trial << " lane " << i << " DUT=" << dp_output[i] << " ref=" << ref << " FAIL\n";
      }
    }
  }

  cout << "\n====================================\n";
  cout << "Test Summary: " << (4 * kNumVectorLanes - failures) << "/" << (4 * kNumVectorLanes) << " passed.\n";
  if (failures > 0) {
    cout << "FAILURE: " << failures << " mismatches.\n";
    CCS_RETURN(1);
  }
  cout << "SUCCESS: All outputs match reference.\n";
  CCS_RETURN(0);
}
