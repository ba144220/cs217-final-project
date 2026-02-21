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

// Zero skipping 
inline void ProductSum(const spec::VectorType in_1, const spec::VectorType in_2, const spec::BitVectorType bitmask, spec::AccumScalarType& out) {
  spec::AccumScalarType out_tmp = 0; 
  
  #pragma hls_unroll yes
  #pragma cluster addtree 
  #pragma cluster_type both  
  for (int j = 0; j < spec::kVectorSize; j++) {
    out_tmp += in_1[j]*in_2[j];
  }
  out = out_tmp;
}

inline void Datapath(spec::VectorType weight_in[spec::kNumVectorLanes], 
              spec::VectorType input_in,
              spec::BitVectorType bitmask[spec::kNumVectorLanes],
              spec::AccumVectorType& accum_out)
{
  spec::AccumVectorType accum_out_tmp; 

  #pragma hls_unroll yes 
  for (int i = 0; i < spec::kNumVectorLanes; i++) {
    ProductSum(weight_in[i], input_in, bitmask[i], accum_out_tmp[i]);
  }

  // Use bitmask to determine which values get passed to each PE
  // Assuming 2:4 sparsity, each PE row effectively holds 2 weight 
  // vectors with half the width.
  // Given this:
  // - weight_in[i] contains the weights for both vector 2*i and 2*i+1
  // - bitmask[i] contains the bitmask for both vector 2*i and 2*i+1
  // - input_in needs to be masked and duplicated to create the correct
  //   input vectors for vector 2*i and 2*i+1
  
  #pragma hls_unroll yes
  for (int i = 0; i < spec::kNumVectorLanes; i++) {
    spec::VectorType masked_input;
    
    // need some compactor logic, I'm not sure how we can avoid hardcoding this
    // whilst still keeping it parallel
    #pragma hls_unroll yes
    for (int j = 0; j < spec::kVectorSize * 2 / 4; j++){
      spec::4BitType 4bit_mask = bitmask[i].slc<4>(j*4);

      spec::ScalarType left, right;

      // WIP IGNORE
      switch(4bit_mask) {
        case 0b0011:
          left = input_in[4*j];
          right = input_in[4*j+1];
          break;
        case 0b0101:
          left = input_in[2*j];
          right = input_in[2*j+1];
          break;
        case 0b0110:
          left = input_in[2*j];
          right = input_in[2*j+1];
          break;
        case 0b1001:
          left = input_in[2*j];
          right = input_in[2*j+1];
          break;
        case 0b1010:
          left = input_in[2*j];
          right = input_in[2*j+1];
          break;
        case 0b1100:
          left = input_in[2*j];
          right = input_in[2*j+1];
          break;
      }

    }
    
  }
  
  accum_out = accum_out_tmp;
}


#endif
