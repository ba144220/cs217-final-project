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
#include <fstream>
#include <sstream>
#include <string>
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
  const bool file_mode = (argc >= 3);
  const char* input_path  = file_mode ? argv[1] : nullptr;
  const char* output_path = file_mode ? argv[2] : nullptr;

  if (file_mode) {
    std::ifstream in(input_path);
    if (!in) {
      cout << "ERROR: Cannot open input file " << input_path << endl;
      CCS_RETURN(1);
    }
    std::ofstream out(output_path);
    if (!out) {
      cout << "ERROR: Cannot open output file " << output_path << endl;
      CCS_RETURN(1);
    }

    int M_cols, file_sparse_m;
    in >> M_cols >> file_sparse_m;
    if (file_sparse_m != M) {
      cout << "ERROR: File SPARSE_M=" << file_sparse_m << " does not match binary M=" << M << endl;
      CCS_RETURN(1);
    }

    int sparse_n_values[16];
    int num_n_values = 0;
    for (int n = 1; n <= M; n *= 2)
      sparse_n_values[num_n_values++] = n;

    spec::VectorType dp_weight[L];
    long long ref_weight[L][V];
    for (int i = 0; i < L; i++) {
      for (int j = 0; j < V; j++) {
        int val;
        in >> val;
        dp_weight[i][j] = (spec::ScalarType)(val & 0xFF);
        ref_weight[i][j] = (long long)dp_weight[i][j];
      }
    }

    // Same Y=WX for all N; number of passes: 4:4 -> 4 passes, 2:4 -> 2, 1:4 -> 1
    for (int ni = 0; ni < num_n_values; ni++) {
      int N = sparse_n_values[ni];
      int num_vectors = M / N;
      int num_runs = M_cols / num_vectors;

      for (int run = 0; run < num_runs; run++) {
        spec::VectorType dp_input;
        spec::SparseIndexType dp_index[V];
        for (int j = 0; j < V; j++) {
          int v;
          in >> v;
          dp_input[j] = (spec::ScalarType)(v & 0xFF);
        }
        for (int j = 0; j < V; j++) {
          int idx;
          in >> idx;
          dp_index[j] = (spec::SparseIndexType)idx;
        }

        spec::AccumScalarType dp_output[L][M];
        CCS_DESIGN(Datapath)(dp_weight, dp_input, dp_index, dp_output);

        long long dut_combined[M][L];
        for (int v = 0; v < num_vectors; v++) {
          for (int i = 0; i < L; i++) {
            long long sum = 0;
            for (int s = v * N; s < (v + 1) * N; s++) {
              sum += (long long)dp_output[i][s];
            }
            dut_combined[v][i] = sum;
          }
        }

        for (int i = 0; i < L; i++) {
          for (int v = 0; v < num_vectors; v++) {
            if (v > 0) out << " ";
            out << dut_combined[v][i];
          }
          out << "\n";
        }
      }
    }
    out.close();
    in.close();
    cout << "Wrote " << output_path << endl;
    CCS_RETURN(0);
  }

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
    spec::VectorType dp_weight[L];
    long long ref_weight[L][V];
    for (int i = 0; i < L; i++) {
      for (int j = 0; j < V; j++) {
        dp_weight[i][j] = nvhls::get_rand<spec::kIntWordWidth>();
        ref_weight[i][j] = (long long)dp_weight[i][j];
      }
    }

    // --- Generate random activation vectors ---
    long long raw_act[M][V];  // max M vectors (when N=1)
    for (int v = 0; v < num_vectors; v++) {
      for (int j = 0; j < V; j++) {
        raw_act[v][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();
      }
    }

    // --- Prune ---
    long long sel_vals[M][G][M];
    int       sel_idxs[M][G][M];
    for (int v = 0; v < num_vectors; v++) {
      prune_vector(raw_act[v], N, sel_vals[v], sel_idxs[v]);
    }

    // --- Interleave ---
    spec::VectorType dp_input;
    spec::SparseIndexType dp_index[V];
    dp_input = 0;
    for (int j = 0; j < V; j++) dp_index[j] = 0;
    interleave(N, num_vectors, sel_vals, sel_idxs, dp_input, dp_index);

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
    long long ref_output[M][L];  // [vector][lane]
    for (int v = 0; v < num_vectors; v++) {
      // Build zeroed-out activation vector
      long long zeroed[V];
      for (int j = 0; j < V; j++) zeroed[j] = 0;

      for (int g = 0; g < G; g++) {
        for (int k = 0; k < N; k++) {
          int orig_pos = g * M + sel_idxs[v][g][k];
          zeroed[orig_pos] = sel_vals[v][g][k];
        }
      }

      // Dense matmul
      for (int i = 0; i < L; i++) {
        long long acc = 0;
        for (int j = 0; j < V; j++) {
          acc += ref_weight[i][j] * zeroed[j];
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
