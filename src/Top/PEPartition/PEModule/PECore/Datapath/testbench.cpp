/* N:M sparse Datapath self-checking testbench
 *
 * Tests all sparsity modes (N=1,2,...,M for each power-of-2 N). For each mode:
 *   1. Generate random weights and M/N activation vectors
 *   2. Prune each vector: keep top-N elements per M-group
 *   3. Interleave pruned vectors into the MAC array layout
 *   4. Run the DUT (sparse Datapath)
 *   5. Combine DUT slot sums per vector
 *   6. Ground truth: zero out non-selected elements, dense matmul
 *   7. Compare
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <algorithm>
#include <systemc.h>
#include <mc_scverify.h>
#include <match_scverify.h>
#include "Spec.h"
#include "Datapath.h"
#include <testbench/nvhls_rand.h>

static const int M = spec::kSparseM;
static const int V = spec::kVectorSize;
static const int L = spec::kNumVectorLanes;
static const int G = spec::kNumSparseGroups;

struct PrunedElement {
  long long value;
  int       original_index;
};

static bool cmp_magnitude(const PrunedElement& a, const PrunedElement& b) {
  long long abs_a = a.value < 0 ? -a.value : a.value;
  long long abs_b = b.value < 0 ? -b.value : b.value;
  return abs_a > abs_b;
}

void print_row_segment(const char* label, int row_idx, long long* data, int elements_to_show) {
  printf("%-15s [Row %2d]: ", label, row_idx);
  for (int i = 0; i < elements_to_show; i++) {
      printf("%4lld ", data[i]);
      if ((i + 1) % M == 0) printf("| "); // Visual separator for M-groups
  }
  printf("\n");
}


// Prune one vector: for each M-group, keep top-N elements by magnitude.
// selected_vals[group][i]  = value of i-th selected element (i < N)
// selected_idxs[group][i]  = original index within M-group
static void prune_vector(
    const long long vec[V],
    int N,
    long long selected_vals[G][M],
    int       selected_idxs[G][M])
{
  for (int g = 0; g < G; g++) {
    PrunedElement elems[M];
    for (int k = 0; k < M; k++) {
      elems[k].value          = vec[g * M + k];
      elems[k].original_index = k;
    }
    std::sort(elems, elems + M, cmp_magnitude);
    for (int k = 0; k < N; k++) {
      selected_vals[g][k] = elems[k].value;
      selected_idxs[g][k] = elems[k].original_index;
    }
  }
}

// Build interleaved input vector and index array from pruned vectors.
// num_vectors = M/N vectors, each contributing N elements per group.
static void interleave(
    int N,
    int num_vectors,
    long long selected_vals[][G][M],
    int       selected_idxs[][G][M],
    spec::VectorType& input_out,
    spec::SparseIndexType index_out[V])
{
  for (int g = 0; g < G; g++) {
    for (int v = 0; v < num_vectors; v++) {
      for (int k = 0; k < N; k++) {
        int pos = g * M + v * N + k;
        input_out[pos] = (spec::ScalarType)(selected_vals[v][g][k]);
        index_out[pos] = (spec::SparseIndexType)(selected_idxs[v][g][k]);
      }
    }
  }
}

CCS_MAIN(int argc, char *argv[]) {
  nvhls::set_random_seed();
  srand(time(NULL));

  int total_tests = 0;
  int failures    = 0;

  int sparse_n_values[16];
  int num_n_values = 0;
  for (int n = 1; n <= M; n *= 2)
    sparse_n_values[num_n_values++] = n;

  for (int ni = 0; ni < num_n_values; ni++) {
    int N = sparse_n_values[ni];
    int num_vectors = M / N;

    cout << "\n============================================" << endl;
    cout << "Testing " << N << ":" << M << " sparsity  (" 
         << num_vectors << " vector(s) interleaved)" << endl;
    cout << "============================================" << endl;

    // --- Generate random weights ---
    // spec::VectorType dp_weight[L];
    // long long ref_weight[L][V];
    // for (int i = 0; i < L; i++) {
    //   for (int j = 0; j < V; j++) {
    //     dp_weight[i][j] = nvhls::get_rand<spec::kIntWordWidth>();
    //     ref_weight[i][j] = (long long)dp_weight[i][j];
    //   }
    // }
    long long raw_weight[L*M][V]; // max L*M weights (when N=1)
    for (int i = 0; i < L*M; i++) {
      for (int j = 0; j < V; j++) {
        raw_weight[i][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();
      }
    }

    // --- Generate random activation vectors ---
    // long long raw_act[M][V];  // max M vectors (when N=1)
    // for (int v = 0; v < num_vectors; v++) {
    //   for (int j = 0; j < V; j++) {
    //     raw_act[v][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();
    //   }
    // }
  
    spec::VectorType dp_input;
    long long ref_input[V];
    for (int i = 0; i < V; i++) {
      dp_input[i] = nvhls::get_rand<spec::kIntWordWidth>();
      ref_input[i] = (long long)dp_input[i];
    }

    // --- Prune ---
    // long long sel_vals[M][G][M];
    // int       sel_idxs[M][G][M];
    // for (int v = 0; v < num_vectors; v++) {
    //   prune_vector(raw_act[v], N, sel_vals[v], sel_idxs[v]);
    // }


    // show raw data
    printf("\n--- raw weights (Showing first 2 groups) ---\n");
    for (int i = 0; i < L * num_vectors; i++) {
        print_row_segment("Raw Row", i, raw_weight[i], M * 2);
    }

    // --- Prune weights ---
    long long sel_vals[L*M][G][M];
    int       sel_idxs[L*M][G][M];
    for (int v = 0; v < L*M; v ++){
      prune_vector(raw_weight[v], N, sel_vals[v], sel_idxs[v]);
    }


    // show pruned data
    printf("\n--- pruned weights (Only Top-%d kept) ---\n", N);
    for (int v = 0; v < L * num_vectors; v++) {
        long long visual_row[V] = {0};
        for (int g = 0; g < 2; g++) { // Just show first 2 groups
            for (int k = 0; k < N; k++) {
                visual_row[g * M + sel_idxs[v][g][k]] = sel_vals[v][g][k];
            }
        }
        print_row_segment("Pruned", v, visual_row, M * 2);
    }

    // --- Interleave ---
    // spec::VectorType dp_input;
    // spec::SparseIndexType dp_index[V];
    // dp_input = 0;
    // for (int j = 0; j < V; j++) dp_index[j] = 0;
    // interleave(N, num_vectors, sel_vals, sel_idxs, dp_input, dp_index);

    spec::VectorType dp_weight[L];
    spec::SparseIndexType dp_index[L][V];
    for (int i = 0; i < L; i++) {
      dp_weight[i] = 0;
      for (int j = 0; j < V; j++) {
        dp_index[i][j] = 0;
      }
    }
    for (int i = 0; i < L; i++) {
      interleave(N, num_vectors, &sel_vals[i * num_vectors], &sel_idxs[i * num_vectors], dp_weight[i], dp_index[i]);
    }


    // 3. SHOW COMPRESSED DATA
    printf("\n--- compressed weights (Interleaved into Lanes) ---\n");
    for (int i = 0; i < L; i++) {
        long long compressed_vals[V];
        for(int j=0; j<V; j++) compressed_vals[j] = (long long)dp_weight[i][j];
        print_row_segment("Compressed Lane", i, compressed_vals, M * 2);
    }

    // --- Run DUT ---
    spec::AccumScalarType dp_output[L][M];
    CCS_DESIGN(Datapath)(dp_weight, dp_input, dp_index, dp_output);

    // --- Combine DUT slot sums per vector ---
    // Vector v owns slots v*N .. (v+1)*N - 1
    long long dut_combined[M][L];  // [vector][lane]
    for (int v = 0; v < num_vectors; v++) {
      for (int i = 0; i < L; i++) {
        long long sum = 0;
        for (int s = v * N; s < (v + 1) * N; s++) {
          sum += (long long)dp_output[i][s];
        }
        dut_combined[v][i] = sum;
      }
    }

    // --- Ground truth: zero-out + dense matmul ---
    // long long ref_output[M][L];  // [vector][lane]
    // for (int v = 0; v < num_vectors; v++) {
    //   // Build zeroed-out activation vector
    //   long long zeroed[V];
    //   for (int j = 0; j < V; j++) zeroed[j] = 0;

    //   for (int g = 0; g < G; g++) {
    //     for (int k = 0; k < N; k++) {
    //       int orig_pos = g * M + sel_idxs[v][g][k];
    //       zeroed[orig_pos] = sel_vals[v][g][k];
    //     }
    //   }

    //   // Dense matmul
    //   for (int i = 0; i < L; i++) {
    //     long long acc = 0;
    //     for (int j = 0; j < V; j++) {
    //       acc += ref_weight[i][j] * zeroed[j];
    //     }
    //     ref_output[v][i] = acc;
    //   }
    // }

    long long ref_output[M][L]; 
    for (int i = 0; i < L; i++) {
        for (int v = 0; v < num_vectors; v++) {
            // 1. Identify which dense row we are looking at
            int row_idx = (i * num_vectors) + v;
            
            // 2. Create the pruned version of THIS specific weight row
            long long pruned_weight_row[V];
            for (int j = 0; j < V; j++) pruned_weight_row[j] = 0;

            for (int g = 0; g < G; g++) {
                for (int k = 0; k < N; k++) {
                    int orig_pos = g * M + sel_idxs[row_idx][g][k];
                    pruned_weight_row[orig_pos] = sel_vals[row_idx][g][k];
                }
            }

            // 3. Dense Dot Product: Pruned Weight Row * Dense Input
            long long acc = 0;
            for (int j = 0; j < V; j++) {
                acc += pruned_weight_row[j] * ref_input[j];
            }
            ref_output[v][i] = acc;
        }
    }

    // --- Compare ---
    cout << "\nVec\tLane\tDUT\t\tRef\t\tStatus" << endl;
    for (int v = 0; v < num_vectors; v++) {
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

  // --- Summary ---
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
