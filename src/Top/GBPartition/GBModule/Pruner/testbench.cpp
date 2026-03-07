/* Pruner self-checking testbench
 *
 * Part 1 — Standalone verification:
 *   For each sparsity mode (N = 1, 2, …, M as powers of 2):
 *     1. Generate random dense activation vectors
 *     2. Run Pruner
 *     3. Verify selected elements are the correct top-N per M-group
 *     4. Verify indices map back to original positions
 *
 * Part 2 — Round-trip with Datapath:
 *   For each sparsity mode:
 *     1. Generate random weights and dense activation vectors
 *     2. Pruner -> Datapath -> combine slot sums per vector
 *     3. Ground truth: zero-out non-selected elements, dense matmul
 *     4. Compare
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <algorithm>
#include <systemc.h>
#include <mc_scverify.h>
#include <match_scverify.h>
#include "Spec.h"
#include "Pruner.h"
#include "Datapath.h"
#include <testbench/nvhls_rand.h>

static const int M = spec::kSparseM;
static const int V = spec::kVectorSize;
static const int L = spec::kNumVectorLanes;
static const int G = spec::kNumSparseGroups;

CCS_MAIN(int argc, char *argv[]) {
  nvhls::set_random_seed();
  srand(time(NULL));

  int total_tests = 0;
  int failures    = 0;

  int sparse_n_values[16];
  int num_n_values = 0;
  for (int n = 1; n <= M; n *= 2)
    sparse_n_values[num_n_values++] = n;

  // =================================================================
  // Part 1: Standalone Pruner Verification
  // =================================================================
  cout << "\n########################################" << endl;
  cout << "Part 1: Standalone Pruner Verification" << endl;
  cout << "########################################" << endl;

  for (int ni = 0; ni < num_n_values; ni++) {
    int N = sparse_n_values[ni];
    int S = M / N;

    cout << "\n============================================" << endl;
    cout << "Testing " << N << ":" << M << " sparsity  ("
         << S << " vector(s) interleaved)" << endl;
    cout << "============================================" << endl;

    // Generate S random dense vectors (zero-fill unused slots)
    spec::VectorType dense_in[M];
    long long raw[M][V];
    for (int v = 0; v < S; v++) {
      for (int j = 0; j < V; j++) {
        dense_in[v][j] = nvhls::get_rand<spec::kIntWordWidth>();
        raw[v][j] = (long long)dense_in[v][j];
      }
    }
    for (int v = S; v < M; v++) {
      dense_in[v] = 0;
      for (int j = 0; j < V; j++) raw[v][j] = 0;
    }

    // Run Pruner (DUT)
    spec::VectorType values_out;
    spec::SparseIndexType index_out[V];
    values_out = 0;
    for (int j = 0; j < V; j++) index_out[j] = 0;

    CCS_DESIGN(Pruner)(dense_in, N, values_out, index_out);

    // Verify each vector's selection per group
    for (int v = 0; v < S; v++) {
      for (int g = 0; g < G; g++) {
        bool group_pass = true;

        // Extract selected elements for this vector in this group
        long long sel_vals[M];
        int       sel_idxs[M];
        for (int k = 0; k < N; k++) {
          int pos = g * M + v * N + k;
          sel_vals[k] = (long long)values_out[pos];
          sel_idxs[k] = (int)index_out[pos];
        }

        // Check 1: indices in valid range and values match original
        for (int k = 0; k < N; k++) {
          total_tests++;
          int idx = sel_idxs[k];
          if (idx < 0 || idx >= M) {
            cout << "FAIL: v=" << v << " g=" << g << " k=" << k
                 << " index " << idx << " out of range" << endl;
            group_pass = false;
            failures++;
            continue;
          }
          long long orig = raw[v][g * M + idx];
          if (sel_vals[k] != orig) {
            cout << "FAIL: v=" << v << " g=" << g << " k=" << k
                 << " value mismatch: got " << sel_vals[k]
                 << " expected " << orig << " at idx " << idx << endl;
            group_pass = false;
            failures++;
          }
        }

        // Check 2: all indices within this selection are distinct
        for (int a = 0; a < N && group_pass; a++) {
          for (int b = a + 1; b < N; b++) {
            if (sel_idxs[a] == sel_idxs[b]) {
              total_tests++;
              cout << "FAIL: v=" << v << " g=" << g
                   << " duplicate index " << sel_idxs[a] << endl;
              group_pass = false;
              failures++;
            }
          }
        }

        // Check 3: no non-selected element has value strictly greater
        // than the minimum selected value (correctness of top-N)
        long long min_sel = sel_vals[0];
        for (int k = 1; k < N; k++) {
          if (sel_vals[k] < min_sel) min_sel = sel_vals[k];
        }

        bool is_selected[8] = {};
        for (int k = 0; k < N; k++) is_selected[sel_idxs[k]] = true;

        for (int j = 0; j < M; j++) {
          if (!is_selected[j]) {
            total_tests++;
            long long non_sel = raw[v][g * M + j];
            if (non_sel > min_sel) {
              cout << "FAIL: v=" << v << " g=" << g
                   << " non-selected idx " << j << " value " << non_sel
                   << " > min selected " << min_sel << endl;
              group_pass = false;
              failures++;
            }
          }
        }

        cout << "v=" << v << " g=" << g
             << (group_pass ? " PASS" : " FAIL") << endl;
      }
    }
  }

  // =================================================================
  // Part 2: Round-trip Pruner + Datapath
  // =================================================================
  cout << "\n########################################" << endl;
  cout << "Part 2: Round-trip Pruner + Datapath" << endl;
  cout << "########################################" << endl;

  for (int ni = 0; ni < num_n_values; ni++) {
    int N = sparse_n_values[ni];
    int S = M / N;

    cout << "\n============================================" << endl;
    cout << "Round-trip " << N << ":" << M << " sparsity  ("
         << S << " vector(s))" << endl;
    cout << "============================================" << endl;

    // Generate random weights
    spec::VectorType dp_weight[L];
    long long ref_weight[L][V];
    for (int i = 0; i < L; i++) {
      for (int j = 0; j < V; j++) {
        dp_weight[i][j] = nvhls::get_rand<spec::kIntWordWidth>();
        ref_weight[i][j] = (long long)dp_weight[i][j];
      }
    }

    // Generate random dense activation vectors
    spec::VectorType dense_in[M];
    long long raw[M][V];
    for (int v = 0; v < S; v++) {
      for (int j = 0; j < V; j++) {
        dense_in[v][j] = nvhls::get_rand<spec::kIntWordWidth>();
        raw[v][j] = (long long)dense_in[v][j];
      }
    }
    for (int v = S; v < M; v++) {
      dense_in[v] = 0;
      for (int j = 0; j < V; j++) raw[v][j] = 0;
    }

    // Pruner
    spec::VectorType values_out;
    spec::SparseIndexType index_out[V];
    values_out = 0;
    for (int j = 0; j < V; j++) index_out[j] = 0;

    CCS_DESIGN(Pruner)(dense_in, N, values_out, index_out);

    // Datapath (called directly, not as DUT)
    spec::AccumScalarType dp_output[L][M];
    Datapath(dp_weight, values_out, index_out, dp_output);

    // Combine slot sums per vector: vector v owns slots v*N..(v+1)*N-1
    long long dut_combined[M][L];
    for (int v = 0; v < S; v++) {
      for (int i = 0; i < L; i++) {
        long long sum = 0;
        for (int s = v * N; s < (v + 1) * N; s++) {
          sum += (long long)dp_output[i][s];
        }
        dut_combined[v][i] = sum;
      }
    }

    // Ground truth: reconstruct each vector from the Pruner's selections,
    // zero-pad non-selected positions, then dense matmul.
    long long ref_output[M][L];
    for (int v = 0; v < S; v++) {
      long long zeroed[V];
      for (int j = 0; j < V; j++) zeroed[j] = 0;

      for (int g = 0; g < G; g++) {
        for (int k = 0; k < N; k++) {
          int pos      = g * M + v * N + k;
          int orig_idx = (int)index_out[pos];
          zeroed[g * M + orig_idx] = (long long)values_out[pos];
        }
      }

      for (int i = 0; i < L; i++) {
        long long acc = 0;
        for (int j = 0; j < V; j++) {
          acc += ref_weight[i][j] * zeroed[j];
        }
        ref_output[v][i] = acc;
      }
    }

    // Compare
    cout << "\nVec\tLane\tDUT\t\tRef\t\tStatus" << endl;
    for (int v = 0; v < S; v++) {
      for (int i = 0; i < L; i++) {
        total_tests++;
        bool pass = (dut_combined[v][i] == ref_output[v][i]);
        if (!pass) failures++;
        cout << v << "\t" << i << "\t" << dut_combined[v][i]
             << "\t\t" << ref_output[v][i]
             << "\t\t" << (pass ? "PASS" : "FAIL") << endl;
      }
    }
  }

  // =================================================================
  // Summary
  // =================================================================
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
