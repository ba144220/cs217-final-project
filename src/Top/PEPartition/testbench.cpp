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
#include "ActUnitSpec.h"

#include "helper.h"
#include "PEPartition.h"

#include <iostream>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <cstdint>

#define NVHLS_VERIFY_BLOCKS (PEPartition)
#include <nvhls_verify.h>

#ifndef CSV_FILE
#define CSV_FILE "./axi_commands_sparse_test.csv"
#endif
#ifndef EXPECTED_OUTPUTS
#define EXPECTED_OUTPUTS 7
#endif
#ifndef EXPECTED_DONES
#define EXPECTED_DONES 3
#endif
#ifdef COV_ENABLE
   #pragma CTC SKIP
#endif

bool correct = true;
bool axiManagerDone = false;

static const int M = spec::kSparseM;
static const int V = spec::kVectorSize;
static const int L = spec::kNumVectorLanes;
static const int G = spec::kNumSparseGroups;

// Parse 128-bit hex string into (hi, lo) as standard MSB-first hex.
// This matches how ManagerFromFile / AXI writes interpret the CSV data field.
static void parse_hex128(const std::string& s, uint64_t& hi, uint64_t& lo) {
  std::string t = s;
  if (t.size() >= 2 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) t = t.substr(2);
  if (t.size() > 32) t = t.substr(t.size() - 32, 32);  // keep LS 128 bits if oversized
  while (t.size() < 32) t = "0" + t;                   // left-pad to 128b
  hi = (uint64_t)strtoull(t.substr(0, 16).c_str(), nullptr, 16);
  lo = (uint64_t)strtoull(t.substr(16, 16).c_str(), nullptr, 16);
}

static spec::ScalarType get_elem(const NVUINTW(spec::VectorType::width)& packed, int j) {
  return (packed >> (spec::kIntWordWidth * j)) & ((1 << spec::kIntWordWidth) - 1);
}

// ReLU reference (same as PEModule testbench): 16-bit fixed in -> 16-bit fixed out
static void Relu_ref(const spec::ActVectorType& in, spec::ActVectorType& out) {
  for (int i = 0; i < spec::kNumVectorLanes; i++) {
    float in_float = fixed2float<spec::kActWordWidth, spec::kActNumFrac>(in[i]);
    float out_float = (in_float > 0.f) ? in_float : 0.f;
    out[i] = (spec::ActScalarType)(out_float * (1 << spec::kActNumFrac));
  }
}

// Golden as ActVectorType (16-bit per lane): MAC + scale + clamp + integer ReLU (no float round-trip)
// so 16-bit value matches DUT before ActUnit's 16→8 conversion
static spec::ActVectorType golden_one_output_act(
    const NVUINTW(spec::VectorType::width) weight[L],
    const NVUINTW(spec::VectorType::width)& input_packed,
    const uint32_t index_per_lane[L],
    int base_slot, int N)
{
  spec::ActVectorType act_out;
  for (int i = 0; i < L; i++) {
    long long combined = 0;
    uint32_t index_packed = index_per_lane[i];
    for (int g = 0; g < G; g++) {
      for (int k = 0; k < N; k++) {
        int pos = g * M + base_slot + k;
        int idx = (int)((index_packed >> (pos * spec::kSparseIndexWidth)) & ((1 << spec::kSparseIndexWidth) - 1));
        int in_pos = g * M + idx;
        long long wv = (long long)get_elem(weight[i], pos);
        long long inv = (long long)get_elem(input_packed, in_pos);
        combined += wv * inv;
      }
    }
    long long scaled = (combined * (long long)spec::kAccumScale) >> spec::kAccumShift;
    if (scaled > spec::kActWordMax) scaled = spec::kActWordMax;
    if (scaled < spec::kActWordMin) scaled = spec::kActWordMin;
    if (scaled < 0) scaled = 0;  // integer ReLU
    act_out[i] = (spec::ActScalarType)scaled;
  }
  return act_out;
}

// Golden: one output vector (16 lanes) from weight-sparse MAC + scale + clamp + ReLU + 8-bit pack
// index_per_lane[i] = packed 32-bit indices for lane i (16 positions × 2 bits each for M=4)
static NVUINTW(spec::VectorType::width) golden_one_output(
    const NVUINTW(spec::VectorType::width) weight[L],
    const NVUINTW(spec::VectorType::width)& input_packed,
    const uint32_t index_per_lane[L],
    int base_slot, int N)
{
  NVUINTW(spec::VectorType::width) out = 0;
  for (int i = 0; i < L; i++) {
    long long combined = 0;
    uint32_t index_packed = index_per_lane[i];
    for (int g = 0; g < G; g++) {
      for (int k = 0; k < N; k++) {
        int pos = g * M + base_slot + k;
        int idx = (int)((index_packed >> (pos * spec::kSparseIndexWidth)) & ((1 << spec::kSparseIndexWidth) - 1));
        int in_pos = g * M + idx;
        long long wv = (long long)get_elem(weight[i], pos);
        long long inv = (long long)get_elem(input_packed, in_pos);
        combined += wv * inv;
      }
    }
    long long scaled = (combined * (long long)spec::kAccumScale) >> spec::kAccumShift;
    if (scaled > spec::kActWordMax) scaled = spec::kActWordMax;
    if (scaled < spec::kActWordMin) scaled = spec::kActWordMin;
    if (scaled < 0) scaled = 0;  // ReLU
    spec::ScalarType out8 = (spec::ScalarType)((scaled >> 8) & 0xFF);  // 16b -> 8b high byte
    out.set_slc<spec::kIntWordWidth>(i * spec::kIntWordWidth, out8);
  }
  return out;
}

// Parse CSV and compute expected outputs; returns vector of 128-bit expected .data
static std::vector<NVUINTW(spec::VectorType::width)> compute_expected_from_csv(const char* csv_path) {
  std::vector<NVUINTW(spec::VectorType::width)> expected;
  std::ifstream f(csv_path);
  if (!f.good()) return expected;

  // Replay writes in order and snapshot state at each Start so each run uses correct data
  NVUINTW(spec::VectorType::width) weight[L], input_packed = 0;
  for (int i = 0; i < L; i++) weight[i] = 0;
  uint64_t last_peconfig = 0;
  uint32_t index_state[L];  // 16 per-lane packed indices (32-bit each)
  for (int i = 0; i < L; i++) index_state[i] = 0;
  struct RunState { uint64_t pc; uint32_t index_snapshot[L]; };
  std::vector<RunState> runs;

  std::string line;
  while (std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string a0, rw, addr_s, data_s, a4;
    if (!(std::getline(iss, a0, ',') && std::getline(iss, rw, ',') &&
          std::getline(iss, addr_s, ',') && std::getline(iss, data_s, ','))) continue;
    if (rw != "W") continue;
    uint32_t addr = (uint32_t)strtoul(addr_s.c_str(), nullptr, 0);
    uint64_t data64 = (uint64_t)strtoull(data_s.c_str(), nullptr, 0);

    if (addr == 0x400010u) last_peconfig = data64;
    else if ((addr & 0xFF0000u) == 0x700000u && (addr & 0xF) == 0) {
      int lane = (addr - 0x700000u) / 16;
      if (lane >= 0 && lane < L) index_state[lane] = (uint32_t)data64;
    }
    else if (addr == 0x000000u) {
      RunState rs; rs.pc = last_peconfig;
      for (int i = 0; i < L; i++) rs.index_snapshot[i] = index_state[i];
      runs.push_back(rs);
    }
    else if ((addr & 0xFF0000u) == 0x500000u) {
      int i = (addr - 0x500000u) / 16;
      if (i >= 0 && i < L) {
        uint64_t hi, lo;
        parse_hex128(data_s, hi, lo);
        weight[i] = 0;
        weight[i].set_slc<64>(0, NVUINTW(64)(lo));
        weight[i].set_slc<64>(64, NVUINTW(64)(hi));
      }
    } else if (addr == 0x600000u) {
      uint64_t hi, lo;
      parse_hex128(data_s, hi, lo);
      input_packed.set_slc<64>(0, NVUINTW(64)(lo));
      input_packed.set_slc<64>(64, NVUINTW(64)(hi));
    }
  }

  for (size_t r = 0; r < runs.size(); r++) {
    uint64_t pc = runs[r].pc;
    const uint32_t* index_per_lane = runs[r].index_snapshot;
    int sparse_n = (int)((pc >> 48) & 0xF);
    if (sparse_n == 0) sparse_n = M;
    int S = M / sparse_n;
    for (int v = 0; v < S; v++) {
      NVUINTW(spec::VectorType::width) ev = golden_one_output(weight, input_packed, index_per_lane, v * sparse_n, sparse_n);
      expected.push_back(ev);
    }
  }
  return expected;
}

// Golden vectors as ActVectorType (same as PEModule) for float comparison
static std::vector<spec::ActVectorType> golden_vectors;

static void compute_golden_vectors_from_csv(const char* csv_path) {
  golden_vectors.clear();
  std::ifstream f(csv_path);
  if (!f.good()) return;

  NVUINTW(spec::VectorType::width) weight[L], input_packed = 0;
  for (int i = 0; i < L; i++) weight[i] = 0;
  uint64_t last_peconfig = 0;
  uint32_t index_state[L];
  for (int i = 0; i < L; i++) index_state[i] = 0;
  struct RunState { uint64_t pc; uint32_t index_snapshot[L]; };
  std::vector<RunState> runs;

  std::string line;
  while (std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string a0, rw, addr_s, data_s, a4;
    if (!(std::getline(iss, a0, ',') && std::getline(iss, rw, ',') &&
          std::getline(iss, addr_s, ',') && std::getline(iss, data_s, ','))) continue;
    if (rw != "W") continue;
    uint32_t addr = (uint32_t)strtoul(addr_s.c_str(), nullptr, 0);
    uint64_t data64 = (uint64_t)strtoull(data_s.c_str(), nullptr, 0);

    if (addr == 0x400010u) last_peconfig = data64;
    else if ((addr & 0xFF0000u) == 0x700000u && (addr & 0xF) == 0) {
      int lane = (addr - 0x700000u) / 16;
      if (lane >= 0 && lane < L) index_state[lane] = (uint32_t)data64;
    }
    else if (addr == 0x000000u) {
      RunState rs; rs.pc = last_peconfig;
      for (int i = 0; i < L; i++) rs.index_snapshot[i] = index_state[i];
      runs.push_back(rs);
    }
    else if ((addr & 0xFF0000u) == 0x500000u) {
      int i = (addr - 0x500000u) / 16;
      if (i >= 0 && i < L) {
        uint64_t hi, lo;
        parse_hex128(data_s, hi, lo);
        weight[i] = 0;
        weight[i].set_slc<64>(0, NVUINTW(64)(lo));
        weight[i].set_slc<64>(64, NVUINTW(64)(hi));
      }
    } else if (addr == 0x600000u) {
      uint64_t hi, lo;
      parse_hex128(data_s, hi, lo);
      input_packed.set_slc<64>(0, NVUINTW(64)(lo));
      input_packed.set_slc<64>(64, NVUINTW(64)(hi));
    }
  }

  for (size_t r = 0; r < runs.size(); r++) {
    uint64_t pc = runs[r].pc;
    const uint32_t* index_per_lane = runs[r].index_snapshot;
    int sparse_n = (int)((pc >> 48) & 0xF);
    if (sparse_n == 0) sparse_n = M;
    int S = M / sparse_n;
    for (int v = 0; v < S; v++) {
      golden_vectors.push_back(golden_one_output_act(weight, input_packed, index_per_lane, v * sparse_n, sparse_n));
    }
  }
}

SC_MODULE(Source) {
  sc_in<bool> clk;
  sc_in<bool> rst;  
  Connections::Out<spec::StreamType>  input_port;
  Connections::Out<bool>              start;  
  
  SC_CTOR(Source) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);

  }
  
  void run(){
    input_port.Reset();
    start.Reset();

    wait(1000);
    while(1){
      wait();
    }
  } //run
};

// Dest: same structure as PEModule testbench — capture outputs, then float compare per lane
SC_MODULE(Dest) {
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<bool>              done;
  Connections::In<spec::StreamType>  output_port;

  std::vector<spec::StreamType> captured_outputs;
  bool done_signal_received;

  SC_CTOR(Dest) : done_signal_received(false) {
    SC_THREAD(PopOutport);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(PopDone);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(OutputCompare);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
    SC_THREAD(SimStop);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void PopOutport() {
    output_port.Reset();
    wait();
    while (1) {
      spec::StreamType output_port_dest;
      if (output_port.PopNB(output_port_dest)) {
        // cout << sc_time_stamp() << " Dest: Received output vector " << captured_outputs.size() << endl;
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
        if (done_dest) done_signal_received = true;
      }
      wait();
    }
  }

  // Same comparison as PEModule: per-lane float diff with threshold 0.1
  void OutputCompare() {
    wait();
    while (1) {
      wait();
      if (done_signal_received && !golden_vectors.empty() && captured_outputs.size() >= golden_vectors.size()) {
        cout << endl << "=== DUT AXI output values (actual values returned, 128-bit hex per vector) ===" << endl;
        for (size_t v = 0; v < captured_outputs.size(); v++) {
          cout << "  Vector " << v << ": 0x";
          for (int b = 15; b >= 0; b--) {
            unsigned int byte_val = (unsigned int)(captured_outputs[v].data[b].to_uint());
            cout << std::hex << std::setw(2) << std::setfill('0') << byte_val;
          }
          cout << std::dec << endl;
        }
        cout << "==================================================================================" << endl << endl;

        cout << "===== Comparing " << golden_vectors.size() << " sparse output vectors (PEModule-style) =====" << endl;
        bool all_passed = true;
        double overall_max_diff = 0.0;

        for (size_t v = 0; v < golden_vectors.size(); v++) {
          cout << "--- Output vector " << v << " ---" << endl;
          bool passed = true;
          for (int i = 0; i < spec::kNumVectorLanes; i++) {
            // DUT outputs 8-bit 4-frac (ActUnit 16→8 conversion). Compare in 8-bit space.
            float dut_float = fixed2float<spec::kIntWordWidth, spec::Act::kActOutNumFrac>((NVINTW(spec::kIntWordWidth))captured_outputs[v].data[i]);
            int g16 = (int)golden_vectors[v][i];  // integer ReLU'd >= 0
            float golden_float = (float)((g16 >> 8) & 0xFF) / 16.0f;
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
    }
  }

  void SimStop() {
    wait();
    while (1) {
      wait();
      // OutputCompare thread performs comparison and sc_stop() when done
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
  
  Connections::Combinational<spec::StreamType>  input_port;
  Connections::Combinational<spec::StreamType>  output_port;
  Connections::Combinational<bool>              done;  
  Connections::Combinational<bool>            start;


  NVHLS_DESIGN(PEPartition) dut;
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
     axi_write("axi_write"){
     
    dut.clk(clk);
    dut.rst(rst);
    dut.if_axi_wr(axi_write);
    dut.if_axi_rd(axi_read);
    dut.input_port(input_port);
    dut.output_port(output_port);
    dut.done(done);
    dut.start(start);

    manager.clk(clk);
    manager.reset_bar(rst);
    manager.done(manager_done);
    manager.if_rd(axi_read);
    manager.if_wr(axi_write);

    source.clk(clk);
    source.rst(rst);
    source.input_port(input_port);
    source.start(start);

    dest.clk(clk);
    dest.rst(rst);
    dest.done(done);
    dest.output_port(output_port);
    				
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
      //cout << "manager.waddr_q.read() = " << hex << manager.addr_pld.addr << endl;
      if (manager_done==1) {      
        std::cout << "@" << sc_time_stamp() <<" AXI Manager has finished issuing AXI commands" << std::endl;
        axiManagerDone = true;
        break;
      }
    }

    wait(160000, SC_NS ); 
    // If timeout happens, test is a fail
    cout << "Error: Simulation timed out! No output popped from DUT" << endl;
    SC_REPORT_ERROR("testbench", "Simulation timeout");
    sc_stop();
  }

};

int sc_main(int argc, char *argv[]) {
  nvhls::set_random_seed();
  NVINT8 test = 14;
  cout << fixed2float<8, 3>(test) << endl;

  compute_golden_vectors_from_csv(CSV_FILE);
  if (!golden_vectors.empty())
    cout << "Using " << golden_vectors.size() << " computed golden vector(s) from CSV (PEModule-style float compare)." << endl;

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
