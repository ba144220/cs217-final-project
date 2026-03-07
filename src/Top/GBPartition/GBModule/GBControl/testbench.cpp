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

#include "Spec.h"
#include "AxiSpec.h"

#include "helper.h"
#include "GBSpec.h"
#include "GBControl.h"

#include <iostream>
#include <sstream>
#include <iomanip>

static const int V = spec::kVectorSize;
static const int M = spec::kSparseM;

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

static void build_config_data(NVUINTW(128)& data,
                              int is_valid, int mode, int is_rnn,
                              int mem_idx1, int mem_idx2,
                              int num_vec1, int num_vec2,
                              int num_ts1, int num_ts2,
                              int sparse_n_val) {
  data = 0;
  data.set_slc(0,  NVUINT1(is_valid));
  data.set_slc(8,  NVUINT3(mode));
  data.set_slc(16, NVUINT1(is_rnn));
  data.set_slc(32, NVUINT3(mem_idx1));
  data.set_slc(40, NVUINT3(mem_idx2));
  data.set_slc(48, NVUINT8(num_vec1));
  data.set_slc(56, NVUINT8(num_vec2));
  data.set_slc(64, NVUINT16(num_ts1));
  data.set_slc(80, NVUINT16(num_ts2));
  data.set_slc(96, NVUINT4(sparse_n_val));
}

static spec::VectorType make_vector(const int vals[V]) {
  spec::VectorType v;
  for (int i = 0; i < V; i++)
    v[i] = (spec::ScalarType)vals[i];
  return v;
}

static void sw_pruner_reference(
    const spec::VectorType dense_in[M],
    int N,
    spec::VectorType& values_out,
    spec::SparseIndexType index_out[V]) {
  Pruner(dense_in, N, values_out, index_out);
}

#define NVHLS_VERIFY_BLOCKS (GBControl)
#include <nvhls_verify.h>
#ifdef COV_ENABLE
   #pragma CTC SKIP
#endif

SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::Out<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Out<bool> start;
  Connections::Out<spec::GB::Large::DataRsp<1>> large_rsp;
  Connections::Out<spec::StreamType> data_in;
  Connections::Out<bool> pe_done;

  SC_CTOR(Source) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void run() {
    rva_in.Reset();
    start.Reset();
    large_rsp.Reset();
    data_in.Reset();
    pe_done.Reset();

    spec::Axi::SubordinateToRVA::Write rva_wr;
    spec::GB::Large::DataRsp<1> rsp;
    spec::StreamType din;

    // ================================================================
    // TEST 1: Dense mode (sparse_n=4, S=1)
    // ================================================================
    cout << sc_time_stamp() << " === TEST 1: Dense mode (N=4, S=1) ===" << endl;

    rva_wr.rw = 1;
    build_config_data(rva_wr.data,
                      /*is_valid*/1, /*mode*/0, /*is_rnn*/0,
                      /*mem1*/1, /*mem2*/2,
                      /*nvec1*/2, /*nvec2*/2,
                      /*nts1*/1, /*nts2*/0,
                      /*sparse_n*/4);
    rva_wr.addr = set_bytes<3>("70_00_10");
    rva_in.Push(rva_wr);
    wait();

    start.Push(true);
    wait(4);

    int v0_data[V] = {10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,5};
    int v1_data[V] = {11,21,31,41,51,61,71,81,91,101,111,121,131,141,151,6};

    rsp.read_vector[0] = make_vector(v0_data);
    large_rsp.Push(rsp);
    wait(4);

    rsp.read_vector[0] = make_vector(v1_data);
    large_rsp.Push(rsp);
    wait(4);

    din.data = make_vector(v0_data);
    din.logical_addr = 0;
    din.sparse_indices = 0;
    data_in.Push(din);
    wait(4);

    din.data = make_vector(v1_data);
    din.logical_addr = 1;
    din.sparse_indices = 0;
    data_in.Push(din);
    wait(4);

    pe_done.Push(true);
    wait(100);

    // ================================================================
    // TEST 2: Sparse 2:4 mode (sparse_n=2, S=2)
    // ================================================================
    cout << sc_time_stamp() << " === TEST 2: Sparse mode (N=2, S=2) ===" << endl;

    rva_wr.rw = 1;
    build_config_data(rva_wr.data,
                      /*is_valid*/1, /*mode*/0, /*is_rnn*/0,
                      /*mem1*/1, /*mem2*/2,
                      /*nvec1*/2, /*nvec2*/4,
                      /*nts1*/1, /*nts2*/0,
                      /*sparse_n*/2);
    rva_wr.addr = set_bytes<3>("70_00_10");
    rva_in.Push(rva_wr);
    wait();

    start.Push(true);
    wait(4);

    int r0_data[V] = {10, 3, 15, 2,  8, 1, 12, 5,  9, 4, 11, 6,  7, 14, 13, 0};
    int r1_data[V] = { 1,  8,  2, 6,  3,12,  4, 9,  5, 9,  6,11, 14,  7,  0,13};
    int r2_data[V] = {20, 5, 25, 3, 18, 2, 22, 7, 19, 6, 21, 8, 17, 24, 23, 1};
    int r3_data[V] = { 2, 18,  4,16,  6,22,  8,19, 10,19, 12,21, 24, 17,  0,23};

    rsp.read_vector[0] = make_vector(r0_data);
    large_rsp.Push(rsp);
    wait(4);

    rsp.read_vector[0] = make_vector(r1_data);
    large_rsp.Push(rsp);
    wait(4);

    rsp.read_vector[0] = make_vector(r2_data);
    large_rsp.Push(rsp);
    wait(4);

    rsp.read_vector[0] = make_vector(r3_data);
    large_rsp.Push(rsp);
    wait(4);

    din.data = make_vector(v0_data);
    din.logical_addr = 0;
    din.sparse_indices = 0;
    data_in.Push(din);
    wait(4);

    din.data = make_vector(v1_data);
    din.logical_addr = 1;
    din.sparse_indices = 0;
    data_in.Push(din);
    wait(4);

    pe_done.Push(true);
    wait(200);
  }
};

SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::In<bool> done;
  Connections::In<spec::GB::Large::DataReq> large_req;
  Connections::In<spec::StreamType> data_out;
  Connections::In<bool> pe_start;

  SC_CTOR(Dest) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void run() {
    rva_out.Reset();
    done.Reset();
    large_req.Reset();
    data_out.Reset();
    pe_start.Reset();

    wait();

    int dense_v0[V] = {10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,5};
    int dense_v1[V] = {11,21,31,41,51,61,71,81,91,101,111,121,131,141,151,6};

    spec::VectorType expected_dense[2];
    expected_dense[0] = make_vector(dense_v0);
    expected_dense[1] = make_vector(dense_v1);

    NVUINTW(spec::kSparseIndexArrayWidth) identity_idx = 0;
    for (int j = 0; j < V; j++) {
      spec::SparseIndexType idx = j % M;
      identity_idx.set_slc(j * spec::kSparseIndexWidth, idx);
    }

    int sparse_r0[V] = {10, 3, 15, 2,  8, 1, 12, 5,  9, 4, 11, 6,  7, 14, 13, 0};
    int sparse_r1[V] = { 1,  8,  2, 6,  3,12,  4, 9,  5, 9,  6,11, 14,  7,  0,13};
    int sparse_r2[V] = {20, 5, 25, 3, 18, 2, 22, 7, 19, 6, 21, 8, 17, 24, 23, 1};
    int sparse_r3[V] = { 2, 18,  4,16,  6,22,  8,19, 10,19, 12,21, 24, 17,  0,23};

    spec::VectorType dense_buf_0[M], dense_buf_1[M];
    dense_buf_0[0] = make_vector(sparse_r0);
    dense_buf_0[1] = make_vector(sparse_r1);
    dense_buf_1[0] = make_vector(sparse_r2);
    dense_buf_1[1] = make_vector(sparse_r3);
    for (int v = 2; v < M; v++) {
      dense_buf_0[v] = 0;
      dense_buf_1[v] = 0;
    }

    spec::VectorType expected_sparse_val[2];
    spec::SparseIndexType expected_sparse_idx_0[V], expected_sparse_idx_1[V];
    sw_pruner_reference(dense_buf_0, 2, expected_sparse_val[0], expected_sparse_idx_0);
    sw_pruner_reference(dense_buf_1, 2, expected_sparse_val[1], expected_sparse_idx_1);

    NVUINTW(spec::kSparseIndexArrayWidth) expected_packed_0 = 0, expected_packed_1 = 0;
    for (int j = 0; j < V; j++) {
      expected_packed_0.set_slc(j * spec::kSparseIndexWidth, expected_sparse_idx_0[j]);
      expected_packed_1.set_slc(j * spec::kSparseIndexWidth, expected_sparse_idx_1[j]);
    }

    int dense_data_out_count = 0;
    int sparse_data_out_count = 0;
    int dense_large_read_count = 0;
    int sparse_large_read_count = 0;
    int done_count = 0;
    int pe_start_count = 0;
    bool in_sparse_test = false;

    while (1) {
      spec::Axi::SubordinateToRVA::Read rva_out_dest;
      spec::StreamType data_out_dest;
      bool pe_start_dest;
      bool done_dest;
      spec::GB::Large::DataReq large_req_dest;

      if (large_req.PopNB(large_req_dest)) {
        if (!large_req_dest.is_write) {
          if (!in_sparse_test) {
            check(large_req_dest.memory_index == 1,
                  "Dense read: memory_index should be 1");
            check(large_req_dest.vector_index == dense_large_read_count,
                  "Dense read: vector_index=" + std::to_string((int)large_req_dest.vector_index)
                  + " expected " + std::to_string(dense_large_read_count));
            dense_large_read_count++;
          } else {
            check(large_req_dest.memory_index == 1,
                  "Sparse read: memory_index should be 1");
            check(large_req_dest.vector_index == sparse_large_read_count,
                  "Sparse read: vector_index=" + std::to_string((int)large_req_dest.vector_index)
                  + " expected " + std::to_string(sparse_large_read_count));
            sparse_large_read_count++;
          }
        } else {
          check(large_req_dest.memory_index == 2,
                "Write-back: memory_index should be 2");
        }
      }

      if (rva_out.PopNB(rva_out_dest)) {
        // AXI read responses (not used in this test)
      }

      if (data_out.PopNB(data_out_dest)) {
        if (!in_sparse_test) {
          cout << sc_time_stamp() << " Dense data_out[" << dense_data_out_count << "]" << endl;
          bool val_match = (data_out_dest.data == expected_dense[dense_data_out_count]);
          check(val_match,
                "Dense data_out values mismatch at index " + std::to_string(dense_data_out_count));
          bool idx_match = (data_out_dest.sparse_indices == identity_idx);
          check(idx_match,
                "Dense sparse_indices should be identity pattern at index "
                + std::to_string(dense_data_out_count));
          if (!val_match || !idx_match) {
            cout << "  got data:    " << hex << data_out_dest.data << endl;
            cout << "  expect data: " << hex << expected_dense[dense_data_out_count] << endl;
            cout << "  got idx:     " << hex << data_out_dest.sparse_indices << endl;
            cout << "  expect idx:  " << hex << identity_idx << endl;
          }
          dense_data_out_count++;
        } else {
          cout << sc_time_stamp() << " Sparse data_out[" << sparse_data_out_count << "]" << endl;
          spec::VectorType& exp_v = expected_sparse_val[sparse_data_out_count];
          NVUINTW(spec::kSparseIndexArrayWidth)& exp_i =
              (sparse_data_out_count == 0) ? expected_packed_0 : expected_packed_1;

          bool val_match = (data_out_dest.data == exp_v);
          check(val_match,
                "Sparse data_out values mismatch at index " + std::to_string(sparse_data_out_count));
          bool idx_match = (data_out_dest.sparse_indices == exp_i);
          check(idx_match,
                "Sparse sparse_indices mismatch at index " + std::to_string(sparse_data_out_count));
          if (!val_match || !idx_match) {
            cout << "  got data:    " << hex << data_out_dest.data << endl;
            cout << "  expect data: " << hex << exp_v << endl;
            cout << "  got idx:     " << hex << data_out_dest.sparse_indices << endl;
            cout << "  expect idx:  " << hex << exp_i << endl;
          }
          sparse_data_out_count++;
        }
      }

      if (pe_start.PopNB(pe_start_dest)) {
        pe_start_count++;
        cout << sc_time_stamp() << " pe_start signal #" << pe_start_count << endl;
      }

      if (done.PopNB(done_dest)) {
        done_count++;
        cout << sc_time_stamp() << " done signal #" << done_count << endl;
        if (done_count == 1) {
          in_sparse_test = true;
        }
      }

      wait();
    }
  }
};

SC_MODULE(testbench) {
  SC_HAS_PROCESS(testbench);
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Combinational<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::Combinational<bool> start;
  Connections::Combinational<bool> done;
  Connections::Combinational<spec::GB::Large::DataReq> large_req;
  Connections::Combinational<spec::GB::Large::DataRsp<1>> large_rsp;
  Connections::Combinational<spec::StreamType> data_out;
  Connections::Combinational<spec::StreamType> data_in;
  Connections::Combinational<bool> pe_start;
  Connections::Combinational<bool> pe_done;

  NVHLS_DESIGN(GBControl) dut;
  Source source;
  Dest dest;

  testbench(sc_module_name name)
      : sc_module(name),
        clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
        rst("rst"),
        dut("dut"),
        source("source"),
        dest("dest") {
    dut.clk(clk);
    dut.rst(rst);
    dut.rva_in(rva_in);
    dut.rva_out(rva_out);
    dut.start(start);
    dut.done(done);
    dut.large_req(large_req);
    dut.large_rsp(large_rsp);
    dut.data_out(data_out);
    dut.data_in(data_in);
    dut.pe_start(pe_start);
    dut.pe_done(pe_done);

    source.clk(clk);
    source.rst(rst);
    source.rva_in(rva_in);
    source.start(start);
    source.large_rsp(large_rsp);
    source.data_in(data_in);
    source.pe_done(pe_done);

    dest.clk(clk);
    dest.rst(rst);
    dest.rva_out(rva_out);
    dest.done(done);
    dest.large_req(large_req);
    dest.data_out(data_out);
    dest.pe_start(pe_start);

    SC_THREAD(run);
  }

  void run() {
    wait(2, SC_NS);
    cout << "@" << sc_time_stamp() << " Asserting reset" << endl;
    rst.write(false);
    wait(2, SC_NS);
    rst.write(true);
    cout << "@" << sc_time_stamp() << " De-Asserting reset" << endl;
    wait(2000, SC_NS);

    cout << endl;
    cout << "========================================" << endl;
    cout << " GBControl Sparse Testbench Results" << endl;
    cout << "========================================" << endl;
    cout << " PASSED: " << test_pass_count << endl;
    cout << " FAILED: " << test_fail_count << endl;
    cout << "========================================" << endl;

    if (test_fail_count > 0)
      cout << "TESTBENCH FAIL" << endl;
    else
      cout << "TESTBENCH PASS" << endl;

    sc_stop();
  }
};


int sc_main(int argc, char* argv[]) {
  nvhls::set_random_seed();

  testbench tb("tb");

  sc_report_handler::set_actions(SC_ERROR, SC_DISPLAY);
  sc_start();

  bool rc = (sc_report_handler::get_count(SC_ERROR) > 0) || (test_fail_count > 0);
  if (rc)
    DCOUT("TESTBENCH FAIL" << endl);
  else
    DCOUT("TESTBENCH PASS" << endl);
  return rc;
}
