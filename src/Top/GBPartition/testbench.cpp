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
#include "GBPartition.h"

#include <iostream>
#include <sstream>
#include <iomanip>

#define NVHLS_VERIFY_BLOCKS (GBPartition)
#include <nvhls_verify.h>

#ifndef CSV_FILE
#define CSV_FILE "./axi_commands_test.csv"
#endif
#ifndef EXPECTED_OUTPUTS
#define EXPECTED_OUTPUTS 1
#endif
#ifndef EXPECTED_STARTS
#define EXPECTED_STARTS 1
#endif
#ifndef EXPECTED_DONES
#define EXPECTED_DONES 1
#endif

#ifdef COV_ENABLE
   #pragma CTC SKIP
#endif

bool correct = true;
bool axiManagerDone = false;

#ifdef VERIFY_OUTPUTS
// Golden-value verification for the sparse test.
// Input vectors must match axi_commands_sparse_test.csv writes to 0x5XXXXX.
// Sparsity levels must match the GBControl config sequence in the CSV.

static const int kMaxExpected = 16;
spec::StreamType expected_outputs[kMaxExpected];

void InitInputVec(spec::VectorType& dst, const unsigned char bytes[spec::kVectorSize]) {
  for (int j = 0; j < spec::kVectorSize; j++) dst[j] = bytes[j];
}

void ComputeExpectedOutputs() {
  spec::VectorType input_vecs[spec::kSparseM];

  // Vec0 @ 0x500000 : 0x298E1EFC3652115C5D0340C6761D3767
  const unsigned char v0[16] = {0x67,0x37,0x1D,0x76,0xC6,0x40,0x03,0x5D,0x5C,0x11,0x52,0x36,0xFC,0x1E,0x8E,0x29};
  // Vec1 @ 0x500100 : 0x1A2B3C4D5E6F708192A3B4C5D6E7F801
  const unsigned char v1[16] = {0x01,0xF8,0xE7,0xD6,0xC5,0xB4,0xA3,0x92,0x81,0x70,0x6F,0x5E,0x4D,0x3C,0x2B,0x1A};
  // Vec2 @ 0x500200 : 0x0F1E2D3C4B5A69788796A5B4C3D2E1F0
  const unsigned char v2[16] = {0xF0,0xE1,0xD2,0xC3,0xB4,0xA5,0x96,0x87,0x78,0x69,0x5A,0x4B,0x3C,0x2D,0x1E,0x0F};
  // Vec3 @ 0x500300 : 0x12345678ABCDEF0123456789ABCDEF01
  const unsigned char v3[16] = {0x01,0xEF,0xCD,0xAB,0x89,0x67,0x45,0x23,0x01,0xEF,0xCD,0xAB,0x78,0x56,0x34,0x12};

  InitInputVec(input_vecs[0], v0);
  InitInputVec(input_vecs[1], v1);
  InitInputVec(input_vecs[2], v2);
  InitInputVec(input_vecs[3], v3);

  // Iteration order from CSV: sparse_n = 4 (dense), 2, 1
  const int sparse_n_seq[] = {4, 2, 1};

  for (int t = 0; t < EXPECTED_OUTPUTS && t < kMaxExpected; t++) {
    int N = sparse_n_seq[t];
    int S = spec::kSparseM / N;

    expected_outputs[t].index = 0;
    expected_outputs[t].logical_addr = 0;

    if (S == 1) {
      expected_outputs[t].data = input_vecs[0];
      spec::SparseIndexArrayType identity = 0;
      #pragma hls_unroll yes
      for (int j = 0; j < spec::kVectorSize; j++) {
        spec::SparseIndexType idx = j % spec::kSparseM;
        identity.set_slc(j * spec::kSparseIndexWidth, idx);
      }
      expected_outputs[t].sparse_indices = identity;
    } else {
      spec::VectorType dense_buf[spec::kSparseM];
      for (int v = 0; v < S; v++) dense_buf[v] = input_vecs[v];
      for (int v = S; v < spec::kSparseM; v++) dense_buf[v] = 0;

      spec::VectorType values_out;
      spec::SparseIndexType index_out[spec::kVectorSize];
      Pruner(dense_buf, N, values_out, index_out);

      expected_outputs[t].data = values_out;
      spec::SparseIndexArrayType packed = 0;
      for (int j = 0; j < spec::kVectorSize; j++) {
        packed.set_slc(j * spec::kSparseIndexWidth, index_out[j]);
      }
      expected_outputs[t].sparse_indices = packed;
    }
  }
}
#endif


SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;  
  Connections::Out<spec::StreamType>  data_in;
  
  SC_CTOR(Source) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }
  
  void run(){
    data_in.Reset();

    wait(1000);
    while(1){
      wait();
    }
  } //run
};

SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<bool>              pe_start;
  Connections::In<bool>              done;
  Connections::In<spec::StreamType>  data_out;
  Connections::Out<bool>             pe_done;

  spec::StreamType data_out_dest;
  bool pe_start_dest;
  bool done_dest;

  int output_count;
  int start_count;
  int done_count;


  SC_CTOR(Dest) {
    output_count = 0;
    start_count = 0;
    done_count = 0;
    SC_THREAD(PopOutport);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(PopStart);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(PopDone);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(SimStop); 
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }  

  void PopOutport() {
   data_out.Reset();
   wait();
 
   while (1) {
     if (data_out.PopNB(data_out_dest)) {
        output_count++;
        cout << sc_time_stamp() << " Design data_out result [" << std::dec << output_count
             << "]: " << std::hex << data_out_dest.data
             << " sparse_indices=" << data_out_dest.sparse_indices << endl;
#ifdef VERIFY_OUTPUTS
        if (output_count <= EXPECTED_OUTPUTS) {
          int idx = output_count - 1;
          bool data_ok = (data_out_dest.data == expected_outputs[idx].data);
          bool idx_ok  = (data_out_dest.sparse_indices == expected_outputs[idx].sparse_indices);
          if (data_ok && idx_ok) {
            cout << "  >> Output [" << std::dec << output_count << "] PASS" << endl;
          } else {
            correct = false;
            cout << "  >> Output [" << std::dec << output_count << "] FAIL" << endl;
            if (!data_ok)
              cout << "     Expected data:    " << std::hex << expected_outputs[idx].data << endl;
            if (!idx_ok)
              cout << "     Expected indices: " << std::hex << expected_outputs[idx].sparse_indices << endl;
          }
        }
#endif
     }
     wait(); 
   }
   
  }

  void PopStart() {
   pe_start.Reset();
   pe_done.Reset();
   wait();
 
   while (1) {
     if (pe_start.PopNB(pe_start_dest)) {
        start_count++;
        cout << sc_time_stamp() << " PE Start signal [" << std::dec << start_count << "]" << endl;
        pe_done.Push(1);
     }
     wait(); 
   }
   
  }

  void PopDone() {
   done.Reset();
   wait();
 
   while (1) {
     if (done.PopNB(done_dest)) {
        done_count++;
        cout << sc_time_stamp() << " Design done [" << std::dec << done_count << "]" << endl;
     }
     wait(); 
   }
   
  }

  void SimStop() {
    wait ();
    while(1) {
      wait();
      if (output_count >= EXPECTED_OUTPUTS && start_count >= EXPECTED_STARTS && done_count >= EXPECTED_DONES && axiManagerDone) {
        sc_stop(); 
      }
    }
  }

};



SC_MODULE(testbench) {
  SC_HAS_PROCESS(testbench);
  ManagerFromFile<spec::Axi::axiCfg> manager;

  sc_clock clk;
  sc_signal<bool> rst;
  sc_signal<bool> manager_done;

  //typename axi::axi4<spec::Axi::axiCfg>::read::chan axi_read;
  //typename axi::axi4<spec::Axi::axiCfg>::write::chan axi_write;
  
  Connections::Combinational<spec::StreamType>  data_in;
  Connections::Combinational<spec::StreamType>  data_out;
  Connections::Combinational<bool>              pe_done;  
  Connections::Combinational<bool>              done;  
  Connections::Combinational<bool>            pe_start;


  NVHLS_DESIGN(GBPartition) dut;
  Source  source;
  Dest    dest;

  typename axi::axi4<spec::Axi::axiCfg>::read::template chan<> axi_read;
  typename axi::axi4<spec::Axi::axiCfg>::write::template chan<> axi_write;

  
  testbench(sc_module_name name)
  : sc_module(name),
     manager("manager", CSV_FILE),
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
    dut.data_in(data_in);
    dut.data_out(data_out);
    dut.pe_done(pe_done);
    dut.gb_done(done);
    dut.pe_start(pe_start);

    manager.clk(clk);
    manager.reset_bar(rst);
    manager.done(manager_done);
    manager.if_rd(axi_read);
    manager.if_wr(axi_write);
    
    source.clk(clk);
    source.rst(rst);
    source.data_in(data_in);

    dest.clk(clk);
    dest.rst(rst);
    dest.pe_start(pe_start);
    dest.done(done);
    dest.data_out(data_out);
    dest.pe_done(pe_done);
    				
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
      if (manager_done==1) {
        std::cout << "@" << sc_time_stamp() <<" AXI Manager has finished issuing AXI commands" << std::endl;
        axiManagerDone = true;
        break;
      }
    }

    wait(300000, SC_NS );
    cout << "Error: Simulation timed out! No output popped from DUT" << endl;
    SC_REPORT_ERROR("testbench", "Simulation timeout");
    sc_stop();
  }
};

int sc_main(int argc, char *argv[]) {
  nvhls::set_random_seed();
  NVINT8 test = 14;
  cout << fixed2float<8, 3>(test) << endl;  

#ifdef VERIFY_OUTPUTS
  ComputeExpectedOutputs();
  cout << "Precomputed " << EXPECTED_OUTPUTS << " expected output(s) for verification." << endl;
#endif

  testbench tb("tb");
  
  sc_report_handler::set_actions(SC_ERROR, SC_DISPLAY);
  sc_start();

  bool rc = (sc_report_handler::get_count(SC_ERROR) > 0);
#ifdef VERIFY_OUTPUTS
  if (!correct) {
    cout << "VERIFICATION FAILED: output mismatch detected." << endl;
    rc = true;
  } else {
    cout << "VERIFICATION PASSED: all outputs match reference." << endl;
  }
#endif
  if (rc)
    DCOUT("TESTBENCH FAIL" << endl);
  else
    DCOUT("TESTBENCH PASS" << endl);
  return rc;
}

#ifdef COV_ENABLE
   #pragma CTC ENDSKIP
#endif
