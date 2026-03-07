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
#include "DataBus.h"
#include <systemc.h>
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
#include <math.h>
#include <queue>
#include <iomanip>

#include "Spec.h"

static int test_pass_count = 0;
static int test_fail_count = 0;

static void check(bool cond, const std::string& msg) {
  if (cond) {
    test_pass_count++;
  } else {
    test_fail_count++;
    cout << "FAIL: " << msg << endl;
  }
}

SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::Out<spec::StreamType> gb_output;
  Connections::Out<spec::StreamType> pe_output[spec::kNumPE];

  SC_CTOR(Source) {
    SC_THREAD(DriveGBSend);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

    SC_THREAD(DriveGBRecv);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void DriveGBSend() {
    gb_output.Reset();
    wait(20);

    {
      spec::StreamType st;
      for (int i = 0; i < spec::kVectorSize; i++) st.data[i] = i + 1;
      st.sparse_indices = 0;
      for (int j = 0; j < spec::kVectorSize; j++) {
        spec::SparseIndexType idx = j % spec::kSparseM;
        st.sparse_indices.set_slc(j * spec::kSparseIndexWidth, idx);
      }
      st.index = 0;
      st.logical_addr = 42;
      cout << sc_time_stamp() << " Source: push dense StreamType to GBSend" << endl;
      gb_output.Push(st);
    }
    wait(30);

    {
      spec::StreamType st;
      for (int i = 0; i < spec::kVectorSize; i++) st.data[i] = (i + 1) * 3;
      st.sparse_indices = 0;
      for (int j = 0; j < spec::kVectorSize; j++) {
        spec::SparseIndexType idx = (j + 1) % spec::kSparseM;
        st.sparse_indices.set_slc(j * spec::kSparseIndexWidth, idx);
      }
      st.index = 1;
      st.logical_addr = 7;
      cout << sc_time_stamp() << " Source: push sparse StreamType to GBSend" << endl;
      gb_output.Push(st);
    }
    wait(50);
  }

  void DriveGBRecv() {
    #pragma hls_unroll yes
    for (int i = 0; i < spec::kNumPE; i++) pe_output[i].Reset();
    wait(200);

    for (int pe = 0; pe < spec::kNumPE; pe++) {
      spec::StreamType st;
      for (int i = 0; i < spec::kVectorSize; i++) st.data[i] = pe * 16 + i;
      st.sparse_indices = 0;
      for (int j = 0; j < spec::kVectorSize; j++) {
        spec::SparseIndexType idx = j % spec::kSparseM;
        st.sparse_indices.set_slc(j * spec::kSparseIndexWidth, idx);
      }
      st.index = 0;
      st.logical_addr = pe;
      cout << sc_time_stamp() << " Source: push StreamType from PE " << pe << " to GBRecv" << endl;
      pe_output[pe].Push(st);
      wait(20);
    }
  }
};

SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<spec::StreamType> pe_inputs[spec::kNumPE];
  Connections::In<spec::StreamType> gb_input;

  SC_CTOR(Dest) {
    #pragma hls_unroll yes
    for (int i = 0; i < spec::kNumPE; i++) {
      SC_THREAD(PopPEInput);
      sensitive << clk.pos();
      async_reset_signal_is(rst, false);
    }

    SC_THREAD(PopGBInput);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void PopPEInput() {
    #pragma hls_unroll yes
    for (int i = 0; i < spec::kNumPE; i++) pe_inputs[i].Reset();
    wait();

    int recv_count = 0;
    spec::StreamType expected[2];

    for (int i = 0; i < spec::kVectorSize; i++) expected[0].data[i] = i + 1;
    expected[0].sparse_indices = 0;
    for (int j = 0; j < spec::kVectorSize; j++) {
      spec::SparseIndexType idx = j % spec::kSparseM;
      expected[0].sparse_indices.set_slc(j * spec::kSparseIndexWidth, idx);
    }
    expected[0].index = 0;
    expected[0].logical_addr = 42;

    for (int i = 0; i < spec::kVectorSize; i++) expected[1].data[i] = (i + 1) * 3;
    expected[1].sparse_indices = 0;
    for (int j = 0; j < spec::kVectorSize; j++) {
      spec::SparseIndexType idx = (j + 1) % spec::kSparseM;
      expected[1].sparse_indices.set_slc(j * spec::kSparseIndexWidth, idx);
    }
    expected[1].index = 1;
    expected[1].logical_addr = 7;

    while (recv_count < 2 * spec::kNumPE) {
      for (int pe = 0; pe < spec::kNumPE; pe++) {
        spec::StreamType got;
        if (pe_inputs[pe].PopNB(got)) {
          int msg_idx = recv_count / spec::kNumPE;
          if (msg_idx < 2) {
            check(got.data == expected[msg_idx].data,
                  "GBSend: PE " + std::to_string(pe) + " msg " + std::to_string(msg_idx) + " data mismatch");
            check(got.sparse_indices == expected[msg_idx].sparse_indices,
                  "GBSend: PE " + std::to_string(pe) + " msg " + std::to_string(msg_idx) + " sparse_indices mismatch");
            check(got.logical_addr == expected[msg_idx].logical_addr,
                  "GBSend: PE " + std::to_string(pe) + " msg " + std::to_string(msg_idx) + " logical_addr mismatch");
          }
          recv_count++;
          cout << sc_time_stamp() << " Dest: PE[" << pe << "] received msg " << msg_idx
               << " logical_addr=" << (int)got.logical_addr << endl;
        }
      }
      wait();
    }
    cout << sc_time_stamp() << " GBSend broadcast test complete (" << recv_count << " messages received)" << endl;
  }

  void PopGBInput() {
    gb_input.Reset();
    wait();

    int recv_count = 0;
    while (recv_count < spec::kNumPE) {
      spec::StreamType got;
      if (gb_input.PopNB(got)) {
        int pe = (int)got.logical_addr;
        bool data_ok = true;
        for (int i = 0; i < spec::kVectorSize; i++) {
          if (got.data[i] != (spec::ScalarType)(pe * 16 + i)) {
            data_ok = false;
            break;
          }
        }
        check(data_ok,
              "GBRecv: data mismatch for PE " + std::to_string(pe));

        NVUINTW(spec::kSparseIndexArrayWidth) expected_idx = 0;
        for (int j = 0; j < spec::kVectorSize; j++) {
          spec::SparseIndexType idx = j % spec::kSparseM;
          expected_idx.set_slc(j * spec::kSparseIndexWidth, idx);
        }
        check(got.sparse_indices == expected_idx,
              "GBRecv: sparse_indices mismatch for PE " + std::to_string(pe));

        recv_count++;
        cout << sc_time_stamp() << " Dest: GB received from PE " << pe << endl;
      }
      wait();
    }
    cout << sc_time_stamp() << " GBRecv crossbar test complete (" << recv_count << " messages received)" << endl;
  }
};


SC_MODULE(testbench) {
  SC_HAS_PROCESS(testbench);
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<spec::StreamType> gb_output;
  Connections::Combinational<spec::StreamType> pe_inputs[spec::kNumPE];
  Connections::Combinational<spec::StreamType> data_in[spec::kNumPE];
  Connections::Combinational<spec::StreamType> data_out;

  GBSend gb_send;
  GBRecv gb_recv;
  Source source;
  Dest   dest;

  testbench(sc_module_name name)
  : sc_module(name),
    clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
    rst("rst"),
    gb_send("gb_send"),
    gb_recv("gb_recv"),
    source("source"),
    dest("dest")
  {
    gb_send.clk(clk);
    gb_send.rst(rst);
    gb_send.gb_output(gb_output);
    for (int i = 0; i < spec::kNumPE; i++) {
      gb_send.pe_inputs[i](pe_inputs[i]);
    }

    gb_recv.clk(clk);
    gb_recv.rst(rst);
    for (int i = 0; i < spec::kNumPE; i++) {
      gb_recv.data_in[i](data_in[i]);
    }
    gb_recv.data_out[0](data_out);

    source.clk(clk);
    source.rst(rst);
    source.gb_output(gb_output);
    for (int i = 0; i < spec::kNumPE; i++) {
      source.pe_output[i](data_in[i]);
    }

    dest.clk(clk);
    dest.rst(rst);
    for (int i = 0; i < spec::kNumPE; i++) {
      dest.pe_inputs[i](pe_inputs[i]);
    }
    dest.gb_input(data_out);

    SC_THREAD(run);
  }

  void run(){
    wait(2, SC_NS );
    std::cout << "@" << sc_time_stamp() <<" Asserting reset" << std::endl;
    rst.write(false);
    wait(2, SC_NS );
    rst.write(true);
    std::cout << "@" << sc_time_stamp() <<" De-Asserting reset" << std::endl;
    wait(2000, SC_NS );

    cout << endl;
    cout << "========================================" << endl;
    cout << " DataBus Sparse Testbench Results" << endl;
    cout << "========================================" << endl;
    cout << " PASSED: " << test_pass_count << endl;
    cout << " FAILED: " << test_fail_count << endl;
    cout << "========================================" << endl;

    if (test_fail_count > 0) {
      cout << "TESTBENCH FAIL" << endl;
      SC_REPORT_ERROR("DataBus", "Test failures detected");
    } else {
      cout << "TESTBENCH PASS" << endl;
    }

    sc_stop();
  }
};

int sc_main(int argc, char *argv[]) {
  nvhls::set_random_seed();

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
