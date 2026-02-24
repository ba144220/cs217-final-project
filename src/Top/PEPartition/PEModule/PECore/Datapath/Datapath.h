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

// N:M sparse ProductSum — processes kSparseFactor columns per call
// to fully utilise kVectorSize MAC units (kSparseFactor * kSparseLen)
inline void ProductSum(
  const spec::SparseVectorType weights[spec::kSparseFactor],
  const spec::SparseIndexVectorType indices[spec::kSparseFactor],
  const spec::VectorType input,
  spec::AccumScalarType out[spec::kSparseFactor]
) {
  #pragma hls_unroll yes
  for (int c = 0; c < spec::kSparseFactor; c++) {
    spec::AccumScalarType acc = 0;

    #pragma hls_unroll yes
    #pragma cluster addtree
    #pragma cluster_type both
    for (int j = 0; j < spec::kSparseLen; j++) {
      int act_idx;
      // If sparse pruning is used, we need to map the index to the actual activation index
      if (spec::kUseSparsePruning) {
        int group = j / spec::kSparseN;
        act_idx = group * spec::kSparseM + (int)indices[c][j];
      } else {
        // If sparse pruning is not used, we can use the index directly
        act_idx = j;
      }
      acc += weights[c][j] * input[act_idx];
    }
    out[c] = acc;
  }
}

inline void Datapath(
  spec::SparseVectorType weight_in[spec::kNumVectorLanes * spec::kSparseFactor],
  spec::SparseIndexVectorType index_in[spec::kNumVectorLanes * spec::kSparseFactor],
  spec::VectorType input_in,
  spec::AccumVectorType accum_out[spec::kSparseFactor])
{
  spec::AccumVectorType accum_out_tmp[spec::kSparseFactor];

  #pragma hls_unroll yes
  for (int i = 0; i < spec::kNumVectorLanes; i++) {
    spec::SparseVectorType weights[spec::kSparseFactor];
    spec::SparseIndexVectorType indices[spec::kSparseFactor];
    spec::AccumScalarType results[spec::kSparseFactor];

    #pragma hls_unroll yes
    for (int c = 0; c < spec::kSparseFactor; c++) {
      weights[c] = weight_in[i * spec::kSparseFactor + c];
      indices[c] = index_in[i * spec::kSparseFactor + c];
    }

    ProductSum(weights, indices, input_in, results);

    #pragma hls_unroll yes
    for (int c = 0; c < spec::kSparseFactor; c++) {
      accum_out_tmp[c][i] = results[c];
    }
  }

  #pragma hls_unroll yes
  for (int c = 0; c < spec::kSparseFactor; c++) {
    accum_out[c] = accum_out_tmp[c];
  }
}


#endif
