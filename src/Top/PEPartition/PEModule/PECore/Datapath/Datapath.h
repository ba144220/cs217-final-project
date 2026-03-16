/*
 * All rights reserved - Stanford University. 
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the "License"); 
 * you may not use this file except in compliance with the License.  
 * You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef __DATAPATH__
#define __DATAPATH__

#include <nvhls_int.h>
#include <nvhls_types.h>
#include "Spec.h"

// Per-lane sparse dot product with weight muxing and slot-level accumulation.
//
// For each slot s (0..M-1), accumulates products across all groups:
//   slot_sums[s] = sum_g( input[g*M+s] * weight[g*M + index[g*M+s]] )
//
// The index at each position selects which weight within the M-group to use,
// enabling N:M sparse activation to be multiplied against the correct weight.
inline void ProductSumSparse(
    const spec::VectorType weight,
    const spec::VectorType input,
    const spec::SparseIndexType index[spec::kVectorSize],
    spec::AccumScalarType slot_sums[spec::kSparseM])
{
  #pragma hls_unroll yes
  for (int s = 0; s < spec::kSparseM; s++) {
    spec::AccumScalarType sum = 0;

    #pragma hls_unroll yes
    #pragma cluster addtree
    #pragma cluster_type both
    for (int g = 0; g < spec::kNumSparseGroups; g++) {
      int pos   = g * spec::kSparseM + s;
      int i_pos = g * spec::kSparseM + (int)index[pos];
      sum += input[i_pos] * weight[pos];
    }
    slot_sums[s] = sum;
  }
}

// Sparse datapath: all kNumVectorLanes lanes in parallel.
//
// Each lane produces kSparseM slot sums. The caller combines them based on
// the runtime sparsity level N:
//   N=1 (1:M): each slot sum is one vector's partial result
//   N=2 (2:M): sum consecutive pairs of slot sums per vector
//   N=M (dense): sum all M slot sums for a single vector
inline void Datapath(
    spec::VectorType weight_in[spec::kNumVectorLanes],
    spec::VectorType input_in,
    spec::SparseIndexType index_in[spec::kNumVectorLanes][spec::kVectorSize],
    spec::AccumScalarType accum_out[spec::kNumVectorLanes][spec::kSparseM])
{
  #pragma hls_unroll yes
  for (int i = 0; i < spec::kNumVectorLanes; i++) {
    ProductSumSparse(weight_in[i], input_in, index_in[i], accum_out[i]);
  }
}

#endif
