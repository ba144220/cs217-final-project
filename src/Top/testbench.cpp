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
#include <systemc.h>
#include <ac_reset_signal_is.h>
#include "axi/axi4.h"
#include <mc_scverify.h>
#include <testbench/nvhls_rand.h>
#include <nvhls_connections.h>
#include <map>
#include <vector>
#include <deque>
#include <utility>
#include <sstream>
#include <string>
#include <cstdlib>
#include <math.h> // testbench only
#include <queue>

#include "axi/testbench/ManagerFromFile.h"
#include "Spec.h"
#include "AxiSpec.h"

#include "helper.h"
#include "Top.h"

#include <iostream>
#include <sstream>
#include <iomanip>

#ifndef CSV_FILE
#define CSV_FILE "./axi_commands_test.csv"
#endif
#ifndef EXPECTED_INTERRUPTS
#define EXPECTED_INTERRUPTS 5
#endif

#define NVHLS_VERIFY_BLOCKS (Top)
#include <nvhls_verify.h>

#ifdef VERIFY_OUTPUTS1
#include "GBPartition/GBModule/Pruner/Pruner.h"
#include "PEPartition/PEModule/PECore/Datapath/Datapath.h"
#include "ActUnitSpec.h"
#include <ac_fixed.h>
#endif

#ifdef COV_ENABLE
   #pragma CTC SKIP
#endif

bool correct = true;
bool axiManagerDone = false;

#ifdef VERIFY_OUTPUTS1
static const int kMaxExpectedVectors = 16;
static int num_expected_vectors = 0;
static spec::VectorType expected_result_vectors[kMaxExpectedVectors];

void InitInputVec(spec::VectorType& dst, const unsigned char bytes[spec::kVectorSize]) {
  for (int j = 0; j < spec::kVectorSize; j++) dst[j] = bytes[j];
}

void ComputeExpectedOutputs(
    const spec::VectorType input_vecs[spec::kSparseM],
    const spec::VectorType weight_vecs[spec::kNumVectorLanes])
{
  const int sparse_n_seq[] = {4, 2, 1};
  const int num_runs = 3;
  num_expected_vectors = 0;

  for (int run = 0; run < num_runs; run++) {
    int N = sparse_n_seq[run];
    int S = spec::kSparseM / N;

    spec::VectorType pruned_values;
    spec::SparseIndexType pruned_indices[spec::kVectorSize];

    if (S == 1) {
      pruned_values = input_vecs[0];
      for (int j = 0; j < spec::kVectorSize; j++)
        pruned_indices[j] = (spec::SparseIndexType)(j % spec::kSparseM);
    } else {
      spec::VectorType dense_buf[spec::kSparseM];
      for (int v = 0; v < S; v++) dense_buf[v] = input_vecs[v];
      for (int v = S; v < spec::kSparseM; v++) dense_buf[v] = 0;
      Pruner(dense_buf, N, pruned_values, pruned_indices);
    }

    spec::AccumScalarType dp_out[spec::kNumVectorLanes][spec::kSparseM];
    spec::VectorType w_in[spec::kNumVectorLanes];
    for (int i = 0; i < spec::kNumVectorLanes; i++) w_in[i] = weight_vecs[i];
    Datapath(w_in, pruned_values, pruned_indices, dp_out);

    for (int v = 0; v < S; v++) {
      spec::VectorType result_vec;
      for (int i = 0; i < spec::kNumVectorLanes; i++) {
        spec::AccumScalarType combined = 0;
        for (int s = v * N; s < (v + 1) * N; s++)
          combined += dp_out[i][s];

        spec::AccumScalarType scaled = (combined * spec::kAccumScale) >> spec::kAccumShift;
        if (scaled > spec::kActWordMax)  scaled = spec::kActWordMax;
        if (scaled < spec::kActWordMin)  scaled = spec::kActWordMin;

        spec::ActScalarType act_val = (spec::ActScalarType)scaled;
        spec::Act::kActOutputPortScalar tmp_scalar = 0;
        tmp_scalar.set_slc(0, act_val);
        spec::Act::kActOutputPortType tmp_output = ConvertToActOutput(tmp_scalar);
        result_vec[i] = nvhls::get_slc<spec::kIntWordWidth>(tmp_output, 0);
      }
      expected_result_vectors[num_expected_vectors++] = result_vec;
    }
  }
}
#endif

SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;  
  
  SC_CTOR(Source) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

  }
  
  void run(){
    wait(1000);
    std::cout << "@" << sc_time_stamp() <<" TB checkpoint " << std::endl;

  } //run
};

SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  sc_in<bool> interrupt;

  int interrupt_count  = 0;

  SC_CTOR(Dest) {
    SC_THREAD(PopInterrupt);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }  


  void PopInterrupt() {
   wait();
 
   while (1) {
     if (interrupt == 1) {
        cout << sc_time_stamp() << " - Interrupt signal issued!" << endl;
        interrupt_count++;
     }

     if (interrupt_count >= EXPECTED_INTERRUPTS && axiManagerDone) {
      break;
     }
     wait(); 
   } // while

   sc_stop();
   
  } //PopInterrupt

};



SC_MODULE(testbench) {
  SC_HAS_PROCESS(testbench);
  ManagerFromFile<spec::Axi::axiCfg, true> master;

  sc_clock clk;
  sc_signal<bool> rst;
  sc_signal<bool> master_done;
  sc_signal<bool> interrupt;

  
  NVHLS_DESIGN(Top) dut;
  Source  source;
  Dest    dest;

  typename axi::axi4<spec::Axi::axiCfg>::read::template chan<> axi_read;
  typename axi::axi4<spec::Axi::axiCfg>::write::template chan<> axi_write;

  
  testbench(sc_module_name name)
  : sc_module(name),
     master("master", CSV_FILE),
     clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
     rst("rst"),
     dut("dut"),
     source("source"),
     dest("dest"),
     axi_read("axi_read"),
     axi_write("axi_write") {
     
    dut.clk(clk);
    dut.rst(rst);
    dut.if_axi_wr(axi_write);
    dut.if_axi_rd(axi_read);
    dut.interrupt(interrupt);

    master.clk(clk);
    master.reset_bar(rst);
    master.done(master_done);
    master.interrupt(interrupt);
    master.if_rd(axi_read);
    master.if_wr(axi_write);
    
    source.clk(clk);
    source.rst(rst);

    dest.clk(clk);
    dest.rst(rst);
    dest.interrupt(interrupt);
    				
    SC_THREAD(run);
  }
  
  
  void run(){
    wait(2, SC_NS );
    std::cout << "@" << sc_time_stamp() <<" Asserting reset" << std::endl;
    rst.write(false);
    wait(2, SC_NS );
    rst.write(true);
    std::cout << "@" << sc_time_stamp() <<" De-Asserting reset" << std::endl;

    while (1) {
      wait(1, SC_NS);
      if (master_done==1) {
        cout << sc_time_stamp() << " Manager has finished issuing AXI Writes" << endl;
        axiManagerDone = true;
        break;
      }
    }

    wait(300000, SC_NS );
    cout << "Error: Simulation timed out! No interrupt from DUT" << endl;
    SC_REPORT_ERROR("testbench", "Simulation timeout");
    sc_stop();
  }
};

int sc_main(int argc, char *argv[]) {
  sc_core::sc_report_handler::set_actions( "/IEEE_Std_1666/deprecated",
                                           sc_core::SC_DO_NOTHING );

  nvhls::set_random_seed();
  NVINT8 test = 14;
  cout << fixed2float<8, 3>(test) << endl;  

#ifdef VERIFY_OUTPUTS1
  {
    unsigned char a0[] = {0x67, 0x37, 0x1D, 0x76, 0xC6, 0x40, 0x03, 0x5D,
                          0x5C, 0x11, 0x52, 0x36, 0xFC, 0x1E, 0x8E, 0x29};
    unsigned char a1[] = {0x01, 0xF8, 0xE7, 0xD6, 0xC5, 0xB4, 0xA3, 0x92,
                          0x81, 0x70, 0x6F, 0x5E, 0x4D, 0x3C, 0x2B, 0x1A};
    unsigned char a2[] = {0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87,
                          0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F};
    unsigned char a3[] = {0x01, 0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23,
                          0x01, 0xEF, 0xCD, 0xAB, 0x78, 0x56, 0x34, 0x12};

    spec::VectorType input_vecs[spec::kSparseM];
    InitInputVec(input_vecs[0], a0);
    InitInputVec(input_vecs[1], a1);
    InitInputVec(input_vecs[2], a2);
    InitInputVec(input_vecs[3], a3);

    unsigned char w_raw[][spec::kVectorSize] = {
      {0x8C, 0xD6, 0xE1, 0x88, 0xD7, 0x21, 0xD4, 0x6B, 0x02, 0x32, 0x7F, 0x5C, 0x67, 0x78, 0x42, 0xC7},
      {0x66, 0x39, 0xC2, 0x5E, 0x2E, 0x27, 0x74, 0xA1, 0xFD, 0xA2, 0xE7, 0x21, 0x6C, 0x9B, 0x31, 0xD0},
      {0x85, 0x1B, 0x8B, 0x17, 0xE2, 0xDD, 0x31, 0xA3, 0x33, 0xDD, 0xE9, 0xB8, 0x7C, 0x54, 0x81, 0x57},
      {0xEB, 0xBB, 0x22, 0x8D, 0x20, 0xD9, 0x92, 0x4E, 0x61, 0xB9, 0xBC, 0x04, 0x83, 0x4B, 0x8C, 0x4C},
      {0x79, 0xA4, 0xBF, 0xC5, 0x87, 0xA4, 0xC7, 0x0D, 0x20, 0xB7, 0xD9, 0xA9, 0x14, 0x54, 0xAD, 0x67},
      {0x2D, 0xCF, 0x09, 0x4A, 0x2C, 0xB3, 0x92, 0x02, 0xF7, 0x83, 0x00, 0xD7, 0xF7, 0x46, 0xAB, 0x69},
      {0xCB, 0x8F, 0x20, 0x27, 0xF4, 0xA7, 0x03, 0xD1, 0x3F, 0x1E, 0x26, 0x9B, 0x74, 0x65, 0x1F, 0x16},
      {0x00, 0x60, 0x35, 0xE1, 0x4A, 0x7A, 0x6A, 0xED, 0xD0, 0x9E, 0x81, 0xB2, 0xEF, 0xB5, 0xBC, 0xAA},
      {0xE4, 0x5E, 0x69, 0xA9, 0xC4, 0x9E, 0x9C, 0xC5, 0xDA, 0x4C, 0x2D, 0x5D, 0x41, 0xD9, 0xD7, 0xF6},
      {0x81, 0xFD, 0x0D, 0x3E, 0x73, 0x19, 0x15, 0x7F, 0x7F, 0x9E, 0x8E, 0xF7, 0xCB, 0x9A, 0x89, 0x17},
      {0x35, 0xD6, 0x3A, 0x4E, 0x81, 0x47, 0xC6, 0xAC, 0xA4, 0x43, 0xA3, 0x69, 0xD1, 0x96, 0xFD, 0xFC},
      {0xA5, 0x1B, 0x37, 0x58, 0x9D, 0x45, 0x82, 0x85, 0x84, 0xD4, 0x65, 0xE0, 0x8D, 0x14, 0x0F, 0x5C},
      {0xA8, 0x15, 0x55, 0x1E, 0xFC, 0x84, 0x66, 0xA9, 0xF6, 0xE0, 0x0A, 0xB3, 0xF7, 0xDB, 0x77, 0xCC},
      {0x20, 0x93, 0x43, 0xDF, 0x11, 0xD0, 0x7F, 0xC9, 0x9D, 0xCD, 0xF2, 0x13, 0x18, 0x49, 0xAA, 0xC5},
      {0x08, 0xE9, 0x4E, 0x2C, 0xB5, 0xE5, 0x0B, 0x52, 0xD4, 0x9D, 0x12, 0x72, 0x9A, 0xF6, 0xE6, 0xB8},
      {0xD6, 0x9C, 0x2D, 0xAE, 0xD0, 0x95, 0x92, 0x67, 0x51, 0xE5, 0xD4, 0xDF, 0xDE, 0x05, 0xB3, 0x38}
    };

    spec::VectorType weight_vecs[spec::kNumVectorLanes];
    for (int i = 0; i < spec::kNumVectorLanes; i++)
      InitInputVec(weight_vecs[i], w_raw[i]);

    ComputeExpectedOutputs(input_vecs, weight_vecs);

    cout << "=== Expected output vectors (hex, for AXI read-back) ===" << endl;
    for (int v = 0; v < num_expected_vectors; v++) {
      cout << "  Vector " << v << ": 0x";
      for (int i = spec::kVectorSize - 1; i >= 0; i--) {
        unsigned int byte_val = (unsigned int)(expected_result_vectors[v][i].to_uint());
        cout << std::hex << std::setw(2) << std::setfill('0') << byte_val;
      }
      cout << std::dec << endl;
    }
    cout << "=======================================================" << endl;
  }
#endif

  testbench tb("tb");
  
  sc_report_handler::set_actions(SC_ERROR, SC_DISPLAY);
  sc_start();

  bool rc = (sc_report_handler::get_count(SC_ERROR) > 0);
  if (rc)
    DCOUT("TESTBENCH FAIL" << endl);
  else
    DCOUT("TESTBENCH PASS" << endl);
  return rc;
}

#ifdef COV_ENABLE
   #pragma CTC ENDSKIP
#endif
