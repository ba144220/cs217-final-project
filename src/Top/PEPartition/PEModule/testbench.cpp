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

#include "PEModule.h"
#include <systemc.h>
#include <mc_scverify.h>
#include <testbench/nvhls_rand.h>
#include <nvhls_connections.h>
#include <vector>
#include <string>
#include <cstdlib>
#include <math.h>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <algorithm>

#include "Spec.h"
#include "AxiSpec.h"
#include "helper.h"

#define NVHLS_VERIFY_BLOCKS (PEModule)
#include <nvhls_verify.h>

static const int SPARSE_N = 2;
static const int M_SP = spec::kSparseM;
static const int V = spec::kVectorSize;
static const int L = spec::kNumVectorLanes;
static const int G = spec::kNumSparseGroups;
static const int S = M_SP / SPARSE_N;

std::vector<spec::ActVectorType> golden_vectors;

static std::string hex128(const NVUINTW(spec::VectorType::width)& x) {
  uint64_t lo = (uint64_t)nvhls::get_slc<64>(x, 0);
  uint64_t hi = (uint64_t)nvhls::get_slc<64>(x, 64);
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << hi << std::setw(16) << lo;
  return oss.str();
}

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
static void prune_vector(
    const long long vec[V],
    int N,
    long long selected_vals[G][M_SP],
    int       selected_idxs[G][M_SP])
{
  for (int g = 0; g < G; g++) {
    PrunedElement elems[M_SP];
    for (int k = 0; k < M_SP; k++) {
      elems[k].value          = vec[g * M_SP + k];
      elems[k].original_index = k;
    }
    std::sort(elems, elems + M_SP, cmp_magnitude);
    for (int k = 0; k < N; k++) {
      selected_vals[g][k] = elems[k].value;
      selected_idxs[g][k] = elems[k].original_index;
    }
  }
}

// Build interleaved weight vector and index array from pruned weight rows.
static void interleave(
    int N,
    int num_vectors,
    long long selected_vals[][G][M_SP],
    int       selected_idxs[][G][M_SP],
    spec::VectorType& weight_out,
    spec::SparseIndexType index_out[V])
{
  for (int g = 0; g < G; g++) {
    for (int v = 0; v < num_vectors; v++) {
      for (int k = 0; k < N; k++) {
        int pos = g * M_SP + v * N + k;
        weight_out[pos] = (spec::ScalarType)(selected_vals[v][g][k]);
        index_out[pos] = (spec::SparseIndexType)(selected_idxs[v][g][k]);
      }
    }
  }
}

// Extract j-th kIntWordWidth element from packed VectorType-width value
static spec::ScalarType get_elem(const NVUINTW(spec::VectorType::width)& packed, int j) {
  return (packed >> (spec::kIntWordWidth * j)) & ((1 << spec::kIntWordWidth) - 1);
}

SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::Out<spec::StreamType> input_port;
  Connections::Out<bool> start;
  Connections::Out<spec::Axi::SubordinateToRVA::Write> rva_in;

  SC_CTOR(Source) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void Tanh_ref(const spec::ActVectorType& in, spec::ActVectorType& out) {
    for (int i = 0; i < spec::kNumVectorLanes; i++) {
      float in_float = fixed2float<spec::kActWordWidth, spec::kActNumFrac>(in[i]);
      float out_float = tanh(in_float);
      out[i] = float2fixed(out_float, spec::kActNumFrac);
    }
  }

  void Relu_ref(const spec::ActVectorType& in, spec::ActVectorType& out) {
    for (int i = 0; i < spec::kNumVectorLanes; i++) {
      float in_float = fixed2float<spec::kActWordWidth, spec::kActNumFrac>(in[i]);
      float out_float = (in_float > 0.f) ? in_float : 0.f;
      out[i] = float2fixed(out_float, spec::kActNumFrac);
    }
  }

  NVINTW(spec::kActWordWidth) float2fixed(const float in, const int frac_bits) {
    return in * (1 << frac_bits);
  }

  void run() {
    start.Reset();
    input_port.Reset();
    rva_in.Reset();
    wait();

    // ---- Generate raw weights: L*S rows of V (one per lane per sparse vector) ----
    long long raw_weight[L * S][V];
    for (int r = 0; r < L * S; r++)
      for (int j = 0; j < V; j++)
        raw_weight[r][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();

    // ---- Prune weights: top-N per M-group for each row ----
    long long sel_vals[L * S][G][M_SP];
    int       sel_idxs[L * S][G][M_SP];
    for (int r = 0; r < L * S; r++)
      prune_vector(raw_weight[r], SPARSE_N, sel_vals[r], sel_idxs[r]);

    // ---- Interleave per lane: lane i gets S pruned rows (i*S .. i*S+S-1) ----
    spec::VectorType dp_weight[L];
    spec::SparseIndexType dp_index[L][V];
    for (int i = 0; i < L; i++) {
      dp_weight[i] = 0;
      for (int j = 0; j < V; j++) dp_index[i][j] = 0;
      interleave(SPARSE_N, S, &sel_vals[i * S], &sel_idxs[i * S], dp_weight[i], dp_index[i]);
    }

    // ---- Generate dense input (no activation pruning) ----
    NVUINTW(spec::VectorType::width) packed_input = 0;
    for (int j = 0; j < V; j++) {
      NVUINTW(spec::kIntWordWidth) val = nvhls::get_rand<spec::kIntWordWidth>();
      packed_input.set_slc(j * spec::kIntWordWidth, val);
    }
    spec::VectorType input_vec;
    for (int j = 0; j < V; j++)
      input_vec[j] = (spec::ScalarType)get_elem(packed_input, j);

    // ---- Golden: weight-sparse MAC per output vector v, then scale + clamp + tanh ----
    for (int v = 0; v < S; v++) {
      spec::ActVectorType ActUnitInput;
      for (int i = 0; i < L; i++) {
        long long combined = 0;
        for (int g = 0; g < G; g++) {
          for (int k = 0; k < SPARSE_N; k++) {
            int pos    = g * M_SP + v * SPARSE_N + k;
            int w_idx  = sel_idxs[i * S + v][g][k];
            int in_pos = g * M_SP + w_idx;
            long long w_elem  = (long long)get_elem(dp_weight[i].to_rawbits(), pos);
            long long in_elem = (long long)get_elem(packed_input, in_pos);
            combined += w_elem * in_elem;
          }
        }
        long long scaled = (combined * (long long)spec::kAccumScale) >> spec::kAccumShift;
        if (scaled > spec::kActWordMax) scaled = spec::kActWordMax;
        else if (scaled < spec::kActWordMin) scaled = spec::kActWordMin;
        ActUnitInput[i] = (spec::ActScalarType)scaled;
      }
      spec::ActVectorType golden_v;
      Relu_ref(ActUnitInput, golden_v);
      golden_vectors.push_back(golden_v);
    }

    // ---- Dump PEPartition-compatible payload (weights/indices/input) ----
    {
      std::ofstream dump("pepartition_payload.csv");
      dump << "# Paste into src/Top/PEPartition/axi_commands_sparse_test.csv\n";
      dump << "# Weights (0x5), Indices (0x7), Input (0x6)\n";
      // weights
      for (int i = 0; i < L; i++) {
        dump << "2,W,0x" << std::hex << std::setw(8) << std::setfill('0') << (0x500000u + i * 16u)
             << ",0x" << hex128(dp_weight[i].to_rawbits()) << ",0\n";
      }
      // indices (32-bit packed) per lane at 0x700000 + i*16
      for (int i = 0; i < L; i++) {
        NVUINTW(V * spec::kSparseIndexWidth) packed_indices = 0;
        for (int j = 0; j < V; j++)
          packed_indices.set_slc(j * spec::kSparseIndexWidth, dp_index[i][j]);
        uint32_t idx32 = (uint32_t)nvhls::get_slc<32>(packed_indices, 0);
        dump << "2,W,0x" << std::hex << std::setw(8) << std::setfill('0') << (0x700000u + i * 16u)
             << ",0x" << std::setw(8) << idx32 << ",0\n";
      }
      // input
      dump << "2,W,0x" << std::hex << std::setw(8) << std::setfill('0') << 0x600000u
           << ",0x" << hex128(input_vec.to_rawbits()) << ",0\n";
      dump.close();
      cout << "Wrote payload file pepartition_payload.csv (weights/indices/input)." << endl;
    }

    // ---- AXI writes to configure and load data ----
    spec::Axi::SubordinateToRVA::Write rva_in_src;

    // PEConfig: is_valid=1, num_manager=1, num_output=1, sparse_n=2
    rva_in_src.rw = 1;
    rva_in_src.data = set_bytes<8>("00_02_01_01_00_00_00_01");
    rva_in_src.addr = set_bytes<3>("40_00_10");
    cout << "    WRITE PEConfig: " << hex << rva_in_src.data << " @ " << rva_in_src.addr << endl;
    rva_in.Push(rva_in_src);
    wait();

    // PEManager 0: num_input=1
    rva_in_src.rw = 1;
    rva_in_src.data = set_bytes<8>("00_00_00_00_00_00_01_00");
    rva_in_src.addr = set_bytes<3>("40_00_20");
    cout << "    WRITE PEManager: " << hex << rva_in_src.data << " @ " << rva_in_src.addr << endl;
    rva_in.Push(rva_in_src);
    wait();

    // Load Weights (per-lane compressed weight + index)
    for (int i = 0; i < L; i++) {
      rva_in_src.rw = 1;
      rva_in_src.data = dp_weight[i].to_rawbits();
      rva_in_src.addr = 0x500000 + i * 16;
      rva_in.Push(rva_in_src);
      wait();

      NVUINTW(V * spec::kSparseIndexWidth) packed_indices = 0;
      for (int j = 0; j < V; j++)
        packed_indices.set_slc(j * spec::kSparseIndexWidth, dp_index[i][j]);
      rva_in_src.rw = 1;
      rva_in_src.data = 0;
      rva_in_src.data.set_slc(0, packed_indices);
      rva_in_src.addr = (0x7u << 20) | (static_cast<uint32_t>(i) << 4);
      rva_in.Push(rva_in_src);
      wait();
    }

    // Load Input (dense)
    rva_in_src.rw = 1;
    rva_in_src.data = input_vec.to_rawbits();
    rva_in_src.addr = 0x600000;
    cout << "    WRITE Input: " << hex << rva_in_src.data << " @ " << rva_in_src.addr << endl;
    rva_in.Push(rva_in_src);
    wait();

    // ActUnit Config: is_valid=1, num_inst=3, num_output=S (2 sparse outputs)
    rva_in_src.rw = 1;
    rva_in_src.data = set_bytes<16>("00_00_00_00_00_00_00_00_00_00_00_02_03_02_00_01");
    rva_in_src.addr = set_bytes<3>("80_00_10");
    cout << "    WRITE ActUnit Config: " << hex << rva_in_src.data << " @ " << rva_in_src.addr << endl;
    rva_in.Push(rva_in_src);
    wait();

    // ActUnit Instructions: INPE(0x30), RELU(0xC0), OUTGB(0x40)
    rva_in_src.rw = 1;
    rva_in_src.data = set_bytes<16>("00_00_00_00_00_00_00_00_00_00_00_00_00_40_C0_30");
    rva_in_src.addr = set_bytes<3>("80_00_20");
    cout << "    WRITE ActUnit Instructions: " << hex << rva_in_src.data << " @ " << rva_in_src.addr << endl;
    rva_in.Push(rva_in_src);
    wait();

    // Start
    rva_in_src.rw = 1;
    rva_in_src.data = 0;
    rva_in_src.addr = set_bytes<3>("00_00_00");
    cout << "    WRITE Start" << endl;
    rva_in.Push(rva_in_src);
    wait();
  }
};

SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::In<spec::StreamType> output_port;
  Connections::In<bool> done;

  std::vector<spec::StreamType> captured_outputs;
  bool done_signal_received;

  SC_CTOR(Dest) {
    done_signal_received = false;
    SC_THREAD(PopDone);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(PopRVAOut);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(PopOutport);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(OutputCompare);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void PopRVAOut() {
    rva_out.Reset();
    wait();
    while(1) {
      spec::Axi::SubordinateToRVA::Read rva_out_dest;
      if (rva_out.PopNB(rva_out_dest)) {
        cout << sc_time_stamp() << " Dest: Received AXI read response." << endl;
      }
      wait();
    }
  }

  void PopOutport() {
    output_port.Reset();
    wait();
    while (1) {
      spec::StreamType output_port_dest;
      if (output_port.PopNB(output_port_dest)) {
        cout << sc_time_stamp() << " Dest: Received output vector " << captured_outputs.size() << endl;
        captured_outputs.push_back(output_port_dest);
      }
      wait();
    }
  }

  void PopDone() {
    done.Reset();
    wait();
    while (1) {
      bool done_dest;
      if (done.PopNB(done_dest)) {
        if (done_dest) {
          done_signal_received = true;
        }
      }
      wait();
    }
  }

  void OutputCompare() {
    while (1) {
      wait();
      if (done_signal_received && captured_outputs.size() >= golden_vectors.size()) {
        cout << endl << "===== Comparing " << golden_vectors.size() << " sparse output vectors =====" << endl;
        bool all_passed = true;
        double overall_max_diff = 0.0;

        for (size_t v = 0; v < golden_vectors.size(); v++) {
          cout << "--- Output vector " << v << " ---" << endl;
          bool passed = true;
          for (int i = 0; i < spec::kNumVectorLanes; i++) {
            float dut_float = fixed2float<spec::kIntWordWidth, spec::Act::kActOutNumFrac>(captured_outputs[v].data[i]);
            float golden_float = fixed2float<spec::kActWordWidth, spec::kActNumFrac>(golden_vectors[v][i]);
            double diff = std::abs(dut_float - golden_float);
            double pct = (std::abs(golden_float) > 1e-6) ? diff * 100.0 / std::abs(golden_float) : 0.0;
            cout << "  lane[" << i << "] DUT=" << dut_float << " Golden=" << golden_float
                 << " diff=" << pct << "%" << (diff > 1e-1 ? " MISMATCH" : "") << endl;
            if (diff > overall_max_diff) overall_max_diff = diff;
            if (diff > 1e-1) {
              passed = false;
              all_passed = false;
            }
          }
          cout << "  Vector " << v << (passed ? " PASS" : " FAIL") << endl;
        }

        cout << endl << "Max difference: " << overall_max_diff << endl;
        if (all_passed) {
          cout << "Max difference " << overall_max_diff << " is less than threshold 0.1" << endl;
          cout << "TESTBENCH PASSED" << endl;
        } else {
          cout << "TESTBENCH FAILED" << endl;
          SC_REPORT_ERROR("testbench", "TESTBENCH FAILED");
        }
        sc_stop();
      }
      wait();
    }
  }
};

SC_MODULE(testbench) {
  SC_HAS_PROCESS(testbench);
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<spec::StreamType> input_port;
  Connections::Combinational<bool> start;
  Connections::Combinational<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Combinational<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::Combinational<spec::StreamType> output_port;
  Connections::Combinational<bool> done;

  NVHLS_DESIGN(PEModule) dut;
  Source  source;
  Dest    dest;

  testbench(sc_module_name name)
  : sc_module(name),
    clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
    rst("rst"),
    dut("dut"),
    source("source"),
    dest("dest")
   {
     dut.clk(clk);
     dut.rst(rst);
     dut.input_port(input_port);
     dut.start(start);
     dut.rva_in(rva_in);
     dut.rva_out(rva_out);
     dut.output_port(output_port);
     dut.done(done);

     source.clk(clk);
     source.rst(rst);
     source.input_port(input_port);
     source.start(start);
     source.rva_in(rva_in);

     dest.clk(clk);
     dest.rst(rst);
     dest.rva_out(rva_out);
     dest.output_port(output_port);
     dest.done(done);

     SC_THREAD(run);
   }

  void run(){
    wait(2, SC_NS );
    std::cout << "@" << sc_time_stamp() <<" Asserting reset" << std::endl;
    rst.write(false);
    wait(10, SC_NS );
    rst.write(true);
    std::cout << "@" << sc_time_stamp() <<" De-Asserting reset" << std::endl;
    wait(5000, SC_NS );
    cout << "Error: Simulation timed out!" << endl;
    SC_REPORT_ERROR("testbench", "Simulation timeout");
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
  return rc;
}
