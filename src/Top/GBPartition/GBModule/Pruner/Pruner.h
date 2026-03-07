

#ifndef __PRUNER__
#define __PRUNER__

#include <nvhls_int.h>
#include <nvhls_types.h>
#include "Spec.h"

// Compare-and-swap: places the larger-valued element at position a.
// Since ScalarType is unsigned, value comparison equals magnitude comparison.
inline void CAS(spec::ScalarType& val_a, spec::SparseIndexType& idx_a,
                spec::ScalarType& val_b, spec::SparseIndexType& idx_b)
{
  if (val_a < val_b) {
    spec::ScalarType    tv = val_a;
    spec::SparseIndexType ti = idx_a;
    val_a = val_b;  idx_a = idx_b;
    val_b = tv;     idx_b = ti;
  }
}

// CAS-based selection network for one M-group.
//
// On entry, vals[0..M-1] hold the group elements and idxs[0..M-1] hold their
// original within-group positions (0..M-1).
//
// On exit, elements are rearranged in descending order of value. The first N
// positions (for any valid power-of-2 N <= M) hold the top-N elements, with
// idxs tracking their original positions.
// TODO: Should be parameterized by M.
inline void PruneGroup(
    spec::ScalarType vals[spec::kSparseM],
    spec::SparseIndexType idxs[spec::kSparseM])
{
#if defined(SPARSE_M_OVERRIDE) && (SPARSE_M_OVERRIDE == 8)
  // === M=8 selection network (7 stages) ===

  // Stages 1-2: M=4 selection on each half independently
  CAS(vals[0], idxs[0], vals[1], idxs[1]);
  CAS(vals[2], idxs[2], vals[3], idxs[3]);
  CAS(vals[4], idxs[4], vals[5], idxs[5]);
  CAS(vals[6], idxs[6], vals[7], idxs[7]);

  CAS(vals[0], idxs[0], vals[3], idxs[3]);
  CAS(vals[1], idxs[1], vals[2], idxs[2]);
  CAS(vals[4], idxs[4], vals[7], idxs[7]);
  CAS(vals[5], idxs[5], vals[6], idxs[6]);

  // Stage 3: sort each half (descending)
  CAS(vals[0], idxs[0], vals[1], idxs[1]);
  CAS(vals[2], idxs[2], vals[3], idxs[3]);
  CAS(vals[4], idxs[4], vals[5], idxs[5]);
  CAS(vals[6], idxs[6], vals[7], idxs[7]);

  // Stage 4: merge two sorted halves
  CAS(vals[0], idxs[0], vals[7], idxs[7]);
  CAS(vals[1], idxs[1], vals[6], idxs[6]);
  CAS(vals[2], idxs[2], vals[5], idxs[5]);
  CAS(vals[3], idxs[3], vals[4], idxs[4]);

  // Stages 5-7: M=4 selection on top-4 (positions 0..3)
  CAS(vals[0], idxs[0], vals[1], idxs[1]);
  CAS(vals[2], idxs[2], vals[3], idxs[3]);

  CAS(vals[0], idxs[0], vals[3], idxs[3]);
  CAS(vals[1], idxs[1], vals[2], idxs[2]);

  CAS(vals[0], idxs[0], vals[1], idxs[1]);

#else
  // === M=4 selection network (3 stages) ===

  // Stage 1: CAS within pairs
  CAS(vals[0], idxs[0], vals[1], idxs[1]);
  CAS(vals[2], idxs[2], vals[3], idxs[3]);

  // Stage 2: CAS across pairs
  CAS(vals[0], idxs[0], vals[3], idxs[3]);
  CAS(vals[1], idxs[1], vals[2], idxs[2]);

  // Stage 3: sort top-2
  CAS(vals[0], idxs[0], vals[1], idxs[1]);

#endif
}

// Prune S=M/N dense activation vectors and interleave into one sparse vector.
//
// For each M-group in each input vector, applies the CAS selection network to
// find the top-N elements by value. Then interleaves the S vectors' selected
// elements: within each group, vector v's N elements fill slots v*N..(v+1)*N-1.
//
// Output format matches PECore's Datapath:
//   values_out  -> input values (fed to input_mem SRAM)
//   index_out   -> per-element within-group indices (fed to sparse_index_mem)
inline void Pruner(
    const spec::VectorType dense_in[spec::kSparseM],
    int N,
    spec::VectorType& values_out,
    spec::SparseIndexType index_out[spec::kVectorSize])
{
  spec::ScalarType      pv[spec::kSparseM][spec::kNumSparseGroups][spec::kSparseM];
  spec::SparseIndexType pi[spec::kSparseM][spec::kNumSparseGroups][spec::kSparseM];

  // Prune every vector's M-groups through the CAS network.
  // Only the first M/N vectors carry meaningful data; the rest are pruned but
  // their results are never read during interleaving.
  #pragma hls_unroll yes
  for (int v = 0; v < spec::kSparseM; v++) {
    #pragma hls_unroll yes
    for (int g = 0; g < spec::kNumSparseGroups; g++) {
      spec::ScalarType      gv[spec::kSparseM];
      spec::SparseIndexType gi[spec::kSparseM];

      #pragma hls_unroll yes
      for (int k = 0; k < spec::kSparseM; k++) {
        gv[k] = dense_in[v][g * spec::kSparseM + k];
        gi[k] = (spec::SparseIndexType)k;
      }

      PruneGroup(gv, gi);

      #pragma hls_unroll yes
      for (int k = 0; k < spec::kSparseM; k++) {
        pv[v][g][k] = gv[k];
        pi[v][g][k] = gi[k];
      }
    }
  }

  // Interleave: slot s in a group belongs to vector s/N, element s%N.
  // Since N is always a power of 2, the division and remainder map to
  // shift/mask in hardware.
  #pragma hls_unroll yes
  for (int g = 0; g < spec::kNumSparseGroups; g++) {
    #pragma hls_unroll yes
    for (int s = 0; s < spec::kSparseM; s++) {
      int vec  = s / N;
      int elem = s - vec * N;
      int pos  = g * spec::kSparseM + s;
      values_out[pos] = pv[vec][g][elem];
      index_out[pos]  = pi[vec][g][elem];
    }
  }
}

#endif
