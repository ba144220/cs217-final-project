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
#include <cstdio>
#include <math.h>
#include <queue>
#include <algorithm>

#include "PECore.h"
#include "Spec.h"
#include "AxiSpec.h"
#include "helper.h"

#include <iostream>
#include <sstream>
#include <iomanip>
#include <fstream>

#define NVHLS_VERIFY_BLOCKS (PECore)
#include <nvhls_verify.h>

#ifdef COV_ENABLE
#pragma CTC SKIP
#endif

static const int M = spec::kSparseM;
static const int V = spec::kVectorSize;
static const int L = spec::kNumVectorLanes;
static const int G = spec::kNumSparseGroups;

// ---------------- Source ----------------
SC_MODULE(Source)
{
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::Out<bool> start;
  Connections::Out<spec::StreamType> input_port;
  Connections::Out<spec::Axi::SubordinateToRVA::Write> rva_in;

  std::vector<spec::Axi::SubordinateToRVA::Write> src_vec;

  SC_CTOR(Source)
  {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void run()
  {
    start.Reset();
    input_port.Reset();
    rva_in.Reset();

    wait();

    for (unsigned i = 0; i < src_vec.size(); i++)
    {
      if (src_vec[i].rw == 1)
      {
        start.Push(false);
        rva_in.Push(src_vec[i]);
      }
      wait();
    }

    wait(100, SC_NS);
    start.Push(true);
    wait(100, SC_NS);

    for (unsigned i = 0; i < src_vec.size(); i++)
    {
      if (src_vec[i].rw == 0)
      {
        start.Push(false);
        rva_in.Push(src_vec[i]);
      }
      wait();
    }
  }
};

// ---------------- Dest ----------------
SC_MODULE(Dest)
{
  sc_in<bool> clk;
  sc_in<bool> rst;
  Connections::In<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::In<spec::ActVectorType> act_port;

  spec::ActVectorType act_port_reg;
  std::vector<spec::ActVectorType> expected_act_vectors;
  std::vector<spec::Axi::SubordinateToRVA::Read> dest_vec;
  spec::Axi::SubordinateToRVA::Read rva_out_dest;
  std::ofstream* output_file = nullptr;  // when set, file mode: write act_port to file

  SC_CTOR(Dest)
  {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

  void set_output_file(std::ofstream* f) { output_file = f; }

  void run()
  {
    rva_out.Reset();
    act_port.Reset();

    wait();

    unsigned int act_idx = 0;
    unsigned int rva_idx = 0;
    while (1)
    {
      if (act_idx < expected_act_vectors.size() && act_port.PopNB(act_port_reg))
      {
        if (output_file)
        {
          for (int j = 0; j < spec::kNumVectorLanes; j++)
          {
            if (j > 0) *output_file << " ";
            *output_file << (int)act_port_reg[j];
          }
          *output_file << std::endl;
        }
        else
        {
          std::cout << "--- ActPort output " << act_idx << " ---" << std::endl;
          bool act_pass = true;
          for (int j = 0; j < spec::kNumVectorLanes; j++)
          {
            bool lane_ok = (act_port_reg[j] == expected_act_vectors[act_idx][j]);
            if (!lane_ok) act_pass = false;
            std::cout << "  lane[" << j << "] got=" << act_port_reg[j]
                      << " exp=" << expected_act_vectors[act_idx][j]
                      << (lane_ok ? " OK" : " MISMATCH") << std::endl;
          }
          if (!act_pass) {
            SC_REPORT_ERROR("Dest", "ActPort output mismatch");
          } else {
            std::cout << "  ActPort output " << act_idx << " PASS" << std::endl;
          }
        }
        act_idx++;
      }

      if (rva_out.PopNB(rva_out_dest))
      {
        assert(rva_idx < dest_vec.size() && "Received more responses than expected.");
        if (rva_out_dest.data != dest_vec[rva_idx].data)
        {
          std::ostringstream oss;
          oss << "AXI read mismatch at resp " << rva_idx
              << ": expected 0x" << std::hex << dest_vec[rva_idx].data
              << " got 0x" << rva_out_dest.data;
          SC_REPORT_ERROR("Dest", oss.str().c_str());
        }
        rva_idx++;
      }

      bool act_done = (act_idx >= expected_act_vectors.size());
      bool rva_done = (rva_idx >= dest_vec.size());
      if (act_done && rva_done)
      {
        std::cout << "All " << act_idx << " act outputs and "
                  << rva_idx << " AXI responses verified." << std::endl;
        sc_stop();
        return;
      }
      wait();
    }
  }
};

// ---------------- TB ----------------
SC_MODULE(testbench)
{
  SC_HAS_PROCESS(testbench);
  sc_clock clk;
  sc_signal<bool> rst;

  Connections::Combinational<bool> start;
  Connections::Combinational<spec::StreamType> input_port;
  Connections::Combinational<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Combinational<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::Combinational<spec::ActVectorType> act_port;
  sc_signal<NVUINT32> SC_SRAM_CONFIG;

  NVHLS_DESIGN(PECore)
  dut;
  Source source;
  Dest dest;
  std::ofstream file_output;  // kept open for file mode

  testbench(sc_module_name name, const char* input_path = nullptr, const char* output_path = nullptr)
      : sc_module(name),
        clk("clk", 1.0, SC_NS, 0.5, 0, SC_NS, true),
        rst("rst"),
        dut("dut"),
        source("source"),
        dest("dest")
  {
    dut.clk(clk);
    dut.rst(rst);
    dut.start(start);
    dut.input_port(input_port);
    dut.rva_in(rva_in);
    dut.rva_out(rva_out);
    dut.act_port(act_port);
    dut.SC_SRAM_CONFIG(SC_SRAM_CONFIG);

    source.clk(clk);
    source.rst(rst);
    source.start(start);
    source.input_port(input_port);
    source.rva_in(rva_in);

    dest.clk(clk);
    dest.rst(rst);
    dest.rva_out(rva_out);
    dest.act_port(act_port);

    if (input_path && output_path)
      testset_from_file(input_path, output_path);
    else
      testset();

    SC_THREAD(run);
  }

  void testset_from_file(const char* input_path, const char* output_path)
  {
    std::ifstream in(input_path);
    if (!in) {
      std::cerr << "ERROR: Cannot open input file " << input_path << std::endl;
      sc_abort();
    }
    file_output.open(output_path);
    if (!file_output) {
      std::cerr << "ERROR: Cannot open output file " << output_path << std::endl;
      sc_abort();
    }
    dest.set_output_file(&file_output);

    int sparse_n;
    in >> sparse_n;
    if (sparse_n < 1 || sparse_n > M) {
      std::cerr << "ERROR: sparse_n must be in [1," << M << "]" << std::endl;
      sc_abort();
    }
    const int S = M / sparse_n;

    spec::Axi::SubordinateToRVA::Write rva_write_tmp;
    spec::Axi::SubordinateToRVA::Read rva_read_tmp;

    NVUINTW(spec::VectorType::width) peconfig_written = 0;
    NVUINTW(spec::VectorType::width) manager_cfg_written = 0;
    NVUINTW(spec::VectorType::width) weight_written[L];
    NVUINTW(spec::VectorType::width) input_written = 0;
    NVUINTW(V * spec::kSparseIndexWidth) index_written = 0;

    // PEConfig: same layout as testset(), sparse_n in second byte (hex)
    char peconfig_str[32];
    snprintf(peconfig_str, sizeof(peconfig_str), "00_%02x_01_01_00_00_00_01", sparse_n);
    rva_write_tmp.rw = 1;
    rva_write_tmp.data = set_bytes<8>(std::string(peconfig_str));
    rva_write_tmp.addr = set_bytes<3>("40_00_10");
    peconfig_written = rva_write_tmp.data;
    source.src_vec.push_back(rva_write_tmp);

    // WEIGHT SRAM from file (16 rows x 16 values)
    for (int i = 0; i < L; i++) {
      NVUINTW(spec::VectorType::width) packed = 0;
      for (int j = 0; j < V; j++) {
        int val;
        in >> val;
        packed.set_slc(j * spec::kIntWordWidth, (NVUINTW(spec::kIntWordWidth))(val & 0xFF));
      }
      rva_write_tmp.rw = 1;
      rva_write_tmp.data = packed;
      rva_write_tmp.addr = (0x5u << 20) | (static_cast<uint32_t>(i) << 4);
      source.src_vec.push_back(rva_write_tmp);
      weight_written[i] = rva_write_tmp.data;
    }

    // One interleaved input vector (V values) and index vector (V values)
    NVUINTW(spec::VectorType::width) packed_input = 0;
    for (int j = 0; j < V; j++) {
      int val;
      in >> val;
      packed_input.set_slc(j * spec::kIntWordWidth, (NVUINTW(spec::kIntWordWidth))(val & 0xFF));
    }
    NVUINTW(V * spec::kSparseIndexWidth) packed_indices = 0;
    for (int j = 0; j < V; j++) {
      int idx;
      in >> idx;
      packed_indices.set_slc(j * spec::kSparseIndexWidth, (NVUINTW(spec::kSparseIndexWidth))idx);
    }

    rva_write_tmp.rw = 1;
    rva_write_tmp.data = packed_input;
    rva_write_tmp.addr = set_bytes<3>("60_00_00");
    input_written = rva_write_tmp.data;
    source.src_vec.push_back(rva_write_tmp);

    rva_write_tmp.rw = 1;
    rva_write_tmp.data = 0;
    rva_write_tmp.data.set_slc(0, packed_indices);
    rva_write_tmp.addr = (0x7u << 20) | (0u << 4);
    index_written = packed_indices;
    source.src_vec.push_back(rva_write_tmp);

    rva_write_tmp.rw = 1;
    rva_write_tmp.data = set_bytes<8>("00_00_00_00_00_00_01_00");
    rva_write_tmp.addr = set_bytes<3>("40_00_20");
    manager_cfg_written = rva_write_tmp.data;
    source.src_vec.push_back(rva_write_tmp);

    // Dummy expected act vectors so Dest knows how many to expect (S)
    for (int v = 0; v < S; v++) {
      spec::ActVectorType dummy;
      for (int i = 0; i < L; i++) dummy[i] = 0;
      dest.expected_act_vectors.push_back(dummy);
    }

    // READs (same as testset())
    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = set_bytes<3>("40_00_10");
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = peconfig_written;
    dest.dest_vec.push_back(rva_read_tmp);

    for (int i = 0; i < L; i++) {
      rva_write_tmp.rw = 0;
      rva_write_tmp.addr = (0x5u << 20) | (static_cast<uint32_t>(i) << 4);
      source.src_vec.push_back(rva_write_tmp);
      rva_read_tmp.data = weight_written[i];
      dest.dest_vec.push_back(rva_read_tmp);
    }

    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = set_bytes<3>("60_00_00");
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = input_written;
    dest.dest_vec.push_back(rva_read_tmp);

    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = (0x7u << 20) | (0u << 4);
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = index_written;
    dest.dest_vec.push_back(rva_read_tmp);

    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = set_bytes<3>("40_00_20");
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = manager_cfg_written;
    dest.dest_vec.push_back(rva_read_tmp);
  }

  // Extract the j-th kIntWordWidth element from a packed VectorType-width value
  static spec::ScalarType get_elem(const NVUINTW(spec::VectorType::width)& packed, int j)
  {
    return (packed >> (spec::kIntWordWidth * j)) & ((1 << spec::kIntWordWidth) - 1);
  }

  void testset()
  {
    const int SPARSE_N = 2;
    const int S = M / SPARSE_N;

    spec::Axi::SubordinateToRVA::Write rva_write_tmp;
    spec::Axi::SubordinateToRVA::Read rva_read_tmp;

    NVUINTW(spec::VectorType::width) peconfig_written = 0;
    NVUINTW(spec::VectorType::width) manager_cfg_written = 0;
    NVUINTW(spec::VectorType::width) weight_written[L];
    NVUINTW(spec::VectorType::width) input_written = 0;
    NVUINTW(V * spec::kSparseIndexWidth) index_written = 0;

    // ---------------------------
    // 1) WRITE PEConfig (sparse_n=2, num_manager=1, num_output=1, is_valid=1)
    //    bits: [0]=is_valid=1, [32:35]=num_manager=1, [40:47]=num_output=1, [48:51]=sparse_n=2
    // ---------------------------
    rva_write_tmp.rw = 1;
    rva_write_tmp.data = set_bytes<8>("00_02_01_01_00_00_00_01");
    rva_write_tmp.addr = set_bytes<3>("40_00_10");
    peconfig_written = rva_write_tmp.data;
    source.src_vec.push_back(rva_write_tmp);

    // ---------------------------
    // 2) WRITE WEIGHT SRAM (16 weight vectors, one per lane)
    // ---------------------------
    for (int i = 0; i < L; i++)
    {
      rva_write_tmp.rw = 1;
      rva_write_tmp.data = nvhls::get_rand<spec::VectorType::width>();
      rva_write_tmp.addr = (0x5u << 20) | (static_cast<uint32_t>(i) << 4);
      source.src_vec.push_back(rva_write_tmp);
      weight_written[i] = rva_write_tmp.data;
    }

    // ---------------------------
    // 3) Generate S=2 random vectors, prune top-N=2 per M-group, interleave
    // ---------------------------
    long long raw_act[M][V]; // max M vectors
    for (int v = 0; v < S; v++)
      for (int j = 0; j < V; j++)
        raw_act[v][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();

    // Prune: for each vector, for each group, keep top-N by value (unsigned)
    long long sel_vals[M][G][M];
    int       sel_idxs[M][G][M];
    for (int v = 0; v < S; v++)
    {
      for (int g = 0; g < G; g++)
      {
        struct Elem { long long val; int idx; } elems[M];
        for (int k = 0; k < M; k++) {
          elems[k].val = raw_act[v][g * M + k];
          elems[k].idx = k;
        }
        // Sort descending by value (unsigned, so larger value = higher magnitude)
        for (int a = 0; a < M; a++)
          for (int b = a + 1; b < M; b++)
            if (elems[b].val > elems[a].val)
              std::swap(elems[a], elems[b]);

        for (int k = 0; k < SPARSE_N; k++) {
          sel_vals[v][g][k] = elems[k].val;
          sel_idxs[v][g][k] = elems[k].idx;
        }
      }
    }

    // Interleave into one input vector + index array
    long long interleaved_val[V] = {};
    int       interleaved_idx[V] = {};
    for (int g = 0; g < G; g++)
      for (int v = 0; v < S; v++)
        for (int k = 0; k < SPARSE_N; k++) {
          int pos = g * M + v * SPARSE_N + k;
          interleaved_val[pos] = sel_vals[v][g][k];
          interleaved_idx[pos] = sel_idxs[v][g][k];
        }

    // Pack into VectorType-width bitvector
    NVUINTW(spec::VectorType::width) packed_input = 0;
    for (int j = 0; j < V; j++) {
      NVUINTW(spec::kIntWordWidth) val = (spec::ScalarType)interleaved_val[j];
      packed_input.set_slc(j * spec::kIntWordWidth, val);
    }

    // Pack indices
    NVUINTW(V * spec::kSparseIndexWidth) packed_indices = 0;
    for (int j = 0; j < V; j++) {
      NVUINTW(spec::kSparseIndexWidth) idx = interleaved_idx[j];
      packed_indices.set_slc(j * spec::kSparseIndexWidth, idx);
    }

    // WRITE INPUT (region 0x6, addr 0)
    rva_write_tmp.rw = 1;
    rva_write_tmp.data = packed_input;
    rva_write_tmp.addr = set_bytes<3>("60_00_00");
    input_written = rva_write_tmp.data;
    source.src_vec.push_back(rva_write_tmp);

    // WRITE SPARSE INDICES (region 0x7, addr 0)
    rva_write_tmp.rw = 1;
    rva_write_tmp.data = 0;
    rva_write_tmp.data.set_slc(0, packed_indices);
    rva_write_tmp.addr = (0x7u << 20) | (0u << 4);
    index_written = packed_indices;
    source.src_vec.push_back(rva_write_tmp);

    // ---------------------------
    // 4) WRITE Manager0 config (num_input=1)
    // ---------------------------
    rva_write_tmp.rw = 1;
    rva_write_tmp.data = set_bytes<8>("00_00_00_00_00_00_01_00");
    rva_write_tmp.addr = set_bytes<3>("40_00_20");
    manager_cfg_written = rva_write_tmp.data;
    source.src_vec.push_back(rva_write_tmp);

    // ---------------------------
    // 5) Compute expected act_port outputs (S=2 vectors)
    // ---------------------------
    for (int v = 0; v < S; v++)
    {
      spec::ActVectorType expected;
      for (int i = 0; i < L; i++)
      {
        long long combined = 0;
        for (int s = v * SPARSE_N; s < (v + 1) * SPARSE_N; s++)
        {
          for (int g = 0; g < G; g++)
          {
            int pos   = g * M + s;
            int w_pos = g * M + interleaved_idx[pos];
            long long in_elem = (long long)get_elem(packed_input, pos);
            long long w_elem  = (long long)get_elem(weight_written[i], w_pos);
            combined += in_elem * w_elem;
          }
        }
        long long scaled = (combined * (long long)spec::kAccumScale) >> spec::kAccumShift;
        if (scaled > spec::kActWordMax) scaled = spec::kActWordMax;
        else if (scaled < spec::kActWordMin) scaled = spec::kActWordMin;
        expected[i] = (spec::ActScalarType)scaled;
      }
      dest.expected_act_vectors.push_back(expected);
    }

    // ---------------------------
    // 6) Issue READs and push expected responses
    // ---------------------------

    // READ PEConfig
    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = set_bytes<3>("40_00_10");
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = peconfig_written;
    dest.dest_vec.push_back(rva_read_tmp);

    // READ WEIGHT SRAM
    for (int i = 0; i < L; i++)
    {
      rva_write_tmp.rw = 0;
      rva_write_tmp.addr = (0x5u << 20) | (static_cast<uint32_t>(i) << 4);
      source.src_vec.push_back(rva_write_tmp);
      rva_read_tmp.data = weight_written[i];
      dest.dest_vec.push_back(rva_read_tmp);
    }

    // READ INPUT SRAM
    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = set_bytes<3>("60_00_00");
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = input_written;
    dest.dest_vec.push_back(rva_read_tmp);

    // READ SPARSE INDICES
    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = (0x7u << 20) | (0u << 4);
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = index_written;
    dest.dest_vec.push_back(rva_read_tmp);

    // READ Manager0 config
    rva_write_tmp.rw = 0;
    rva_write_tmp.addr = set_bytes<3>("40_00_20");
    source.src_vec.push_back(rva_write_tmp);
    rva_read_tmp.data = manager_cfg_written;
    dest.dest_vec.push_back(rva_read_tmp);
  }

  void run()
  {
    wait(2, SC_NS);
    std::cout << "@" << sc_time_stamp() << " Asserting reset" << std::endl;
    rst.write(false);
    wait(2, SC_NS);
    rst.write(true);
    std::cout << "@" << sc_time_stamp() << " De-Asserting reset" << std::endl;

    wait(10000, SC_NS);
    std::cout << "@" << sc_time_stamp() << " sc_stop (timeout)" << std::endl;
    sc_stop();
  }
};

int sc_main(int argc, char *argv[])
{
  nvhls::set_random_seed();

  const char* input_path = (argc >= 3) ? argv[1] : nullptr;
  const char* output_path = (argc >= 3) ? argv[2] : nullptr;
  testbench tb("tb", input_path, output_path);

  sc_report_handler::set_actions(SC_ERROR, SC_DISPLAY);

  sc_start();

  bool rc = (sc_report_handler::get_count(SC_ERROR) > 0);

  if (rc)
    DCOUT("TESTBENCH FAIL" << endl);
  else
    DCOUT("TESTBENCH PASS" << endl);
  return rc;
}
