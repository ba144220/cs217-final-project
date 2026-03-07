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

inline void ProductSum(const spec::VectorType in_1, const spec::VectorType in_2, spec::AccumScalarType out[spec::factor], bool is_sparse = true) {
  spec::AccumScalarType out_tmp[spec::factor]; 
  
  // Calculate spec::factor independent summs in parallel
  #pragma hls_unroll yes
  for (int i = 0; i < spec::factor; i++) {
    out_tmp[i] = 0;
    #pragma hls_unroll yes
    #pragma cluster addtree 
    #pragma cluster_type both  
    for (int j = 0; j < spec::kVectorSize/spec::factor; j++) {

      
      out_tmp[i] += in_1[i * spec::kVectorSize/spec::factor + j] * in_2[i * spec::kVectorSize/spec::factor + j];

      // DEBUG
      CDCOUT(sc_time_stamp() <<  " [PE-CALC] OUT["<< i<< "]: "  << hex << in_1[i * spec::kVectorSize/spec::factor + j] << "*" << hex << in_2[i * spec::kVectorSize/spec::factor + j] <<" = " << hex << out_tmp[i] << dec << endl, 0);
    }
  }

  // if not sparse, sum the sums, else keep separate.
  if (!is_sparse) {
    #pragma hls_unroll yes
    #pragma cluster addtree 
    #pragma cluster_type both  
    for (int i = 1; i < spec::factor; i++) {
      out_tmp[0] += out_tmp[i];
    }
    out[0] = out_tmp[0];

    // this might or might not be necessary
    #pragma hls_unroll yes
    for (int i = 1; i < spec::factor; i++) {
      out[i] = 0;
    }
  } else {
    #pragma hls_unroll yes
    for (int i = 0; i < spec::factor; i++) {
      out[i] = out_tmp[i];
      CDCOUT(sc_time_stamp() << "[PE-CALC] SUM[" << i <<"] :" << hex << out[i] << endl, 0);
    }
  } 
}

inline void Datapath(spec::VectorType weight_in[spec::kNumVectorLanes], 
              spec::VectorType input_in,
              spec::IndexVectorType indeces[spec::kNumVectorLanes],
              spec::AccumVectorType accum_out[spec::factor],
              bool is_sparse)
{
  // Use bitmask to determine which values get passed to each PE
  // Assuming 2:4 sparsity, each PE row effectively holds 2 weight 
  // vectors with half the width.
  // Given this:
  // - weight_in[i] contains the weights for both vector 2*i and 2*i+1
  // - index[i] contains the indices for both vector 2*i and 2*i+1
  // - input_in needs to be masked and duplicated to create the correct
  //   input vectors for vector 2*i and 2*i+1
  
  #pragma hls_unroll yes
  for (int i = 0; i < spec::kNumVectorLanes; i++) {
    spec::VectorType masked_input;
    
    if (is_sparse){
      #pragma hls_unroll yes
      for (int j = 0; j < 2; j ++) { // odd and even vector
        #pragma hls_unroll yes
        for (int k = 0; k < spec::kVectorSize/4; k ++) { // 4 value group
          #pragma hls_unroll yes
          for (int l = 0; l < 2; l++) { // 2 of 4
            masked_input[j * spec::kVectorSize/2 + k * 2 + l] = input_in[indeces[i][j * spec::kVectorSize/2 + k * 2 + l] + k * 4];
          }
        }
      }
    } else {
      masked_input = input_in;
    }

    spec::AccumScalarType accum_out_tmp[spec::factor];
    ProductSum(weight_in[i], masked_input, accum_out_tmp, is_sparse);

    #pragma hls_unroll yes
    for (int f = 0; f < spec::factor; f++) {
      accum_out[f][i] = accum_out_tmp[f];
    }
  }  
}


#endif
