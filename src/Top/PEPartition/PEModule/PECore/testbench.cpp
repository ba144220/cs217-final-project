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
#include <algorithm>

#include "PECore.h"
#include "Spec.h"
#include "AxiSpec.h"
#include "helper.h"

#include <iostream>
#include <sstream>
#include <iomanip>

#define NVHLS_VERIFY_BLOCKS (PECore)
#include <nvhls_verify.h>

#ifdef COV_ENABLE
#pragma CTC SKIP
#endif

static const int M = spec::kSparseM;
static const int V = spec::kVectorSize;
static const int L = spec::kNumVectorLanes;
static const int G = spec::kNumSparseGroups;

struct PrunedElement {
  long long value;
  int       original_index;
};

static bool cmp_magnitude(const PrunedElement& a, const PrunedElement& b) {
  long long abs_a = a.value < 0 ? -a.value : a.value;
  long long abs_b = b.value < 0 ? -b.value : b.value;
  return abs_a > abs_b;
}

void print_row_segment(const char* label, int row_idx, long long* data, int elements_to_show) {
  printf("%-15s [Row %2d]: ", label, row_idx);
  for (int i = 0; i < elements_to_show; i++) {
      printf("%4lld ", data[i]);
      if ((i + 1) % M == 0) printf("| "); // Visual separator for M-groups
  }
  printf("\n");
}


// Prune one vector: for each M-group, keep top-N elements by magnitude.
// selected_vals[group][i]  = value of i-th selected element (i < N)
// selected_idxs[group][i]  = original index within M-group
static void prune_vector(
    const long long vec[V],
    int N,
    long long selected_vals[G][M],
    int       selected_idxs[G][M])
{
  for (int g = 0; g < G; g++) {
    PrunedElement elems[M];
    for (int k = 0; k < M; k++) {
      elems[k].value          = vec[g * M + k];
      elems[k].original_index = k;
    }
    std::sort(elems, elems + M, cmp_magnitude);
    for (int k = 0; k < N; k++) {
      selected_vals[g][k] = elems[k].value;
      selected_idxs[g][k] = elems[k].original_index;
    }
  }
}

// Build interleaved input vector and index array from pruned vectors.
// num_vectors = M/N vectors, each contributing N elements per group.
static void interleave(
    int N,
    int num_vectors,
    long long selected_vals[][G][M],
    int       selected_idxs[][G][M],
    spec::VectorType& input_out,
    spec::SparseIndexType index_out[V])
  {
  for (int g = 0; g < G; g++) {
    for (int v = 0; v < num_vectors; v++) {
      for (int k = 0; k < N; k++) {
        int pos = g * M + v * N + k;
        input_out[pos] = (spec::ScalarType)(selected_vals[v][g][k]);
        index_out[pos] = (spec::SparseIndexType)(selected_idxs[v][g][k]);
      }
    }
  }
}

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

  SC_CTOR(Dest)
  {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }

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

    testset();

    SC_THREAD(run);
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
    const int num_vectors = S;

    spec::Axi::SubordinateToRVA::Write rva_write_tmp;
    spec::Axi::SubordinateToRVA::Read rva_read_tmp;

    NVUINTW(spec::VectorType::width) peconfig_written = 0;
    NVUINTW(spec::VectorType::width) manager_cfg_written = 0;
    NVUINTW(spec::VectorType::width) weight_written[L];
    NVUINTW(spec::VectorType::width) input_written = 0;
    NVUINTW(V * spec::kSparseIndexWidth) index_written[L];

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
    long long raw_weight[L*M][V]; // max L*M weights (when N=1)
    for (int i = 0; i < L*M; i++) {
      for (int j = 0; j < V; j++) {
        raw_weight[i][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();
      }
    }

    // --- Prune weights ---
    long long sel_vals[L*M][G][M];
    int       sel_idxs[L*M][G][M];
    for (int v = 0; v < L*M; v ++){
      prune_vector(raw_weight[v], SPARSE_N, sel_vals[v], sel_idxs[v]);
    }

    spec::VectorType dp_weight[L];
    spec::SparseIndexType dp_index[L][V];
    for (int i = 0; i < L; i++) {
      dp_weight[i] = 0;
      for (int j = 0; j < V; j++) {
        dp_index[i][j] = 0;
      }
    }
    for (int i = 0; i < L; i++) {
      interleave(SPARSE_N, num_vectors, &sel_vals[i * num_vectors], &sel_idxs[i * num_vectors], dp_weight[i], dp_index[i]);
    
    
      rva_write_tmp.rw = 1;
      rva_write_tmp.data = dp_weight[i].to_rawbits();
      rva_write_tmp.addr = (0x5u << 20) | (static_cast<uint32_t>(i) << 4);
      source.src_vec.push_back(rva_write_tmp);
      weight_written[i] = rva_write_tmp.data;


      // Pack and write Sparse Indices to AXI Region 0x7
      NVUINTW(V * spec::kSparseIndexWidth) packed_indices = 0;
      for (int j = 0; j < V; j++) {
        packed_indices.set_slc(j * spec::kSparseIndexWidth, dp_index[i][j]);
      }

      rva_write_tmp.rw = 1;
      rva_write_tmp.data = 0;
      rva_write_tmp.data.set_slc(0, packed_indices);
      rva_write_tmp.addr = (0x7u << 20) | (static_cast<uint32_t>(i) << 4);
      index_written[i] = packed_indices;
      source.src_vec.push_back(rva_write_tmp);
    }


    // // ---------------------------
    // // 3) Generate S=2 random vectors, prune top-N=2 per M-group, interleave
    // // ---------------------------
    // long long raw_act[M][V]; // max M vectors
    // for (int v = 0; v < S; v++)
    //   for (int j = 0; j < V; j++)
    //     raw_act[v][j] = (long long)nvhls::get_rand<spec::kIntWordWidth>();

    // // Prune: for each vector, for each group, keep top-N by value (unsigned)
    // long long sel_vals[M][G][M];
    // int       sel_idxs[M][G][M];
    // for (int v = 0; v < S; v++)
    // {
    //   for (int g = 0; g < G; g++)
    //   {
    //     struct Elem { long long val; int idx; } elems[M];
    //     for (int k = 0; k < M; k++) {
    //       elems[k].val = raw_act[v][g * M + k];
    //       elems[k].idx = k;
    //     }
    //     // Sort descending by value (unsigned, so larger value = higher magnitude)
    //     for (int a = 0; a < M; a++)
    //       for (int b = a + 1; b < M; b++)
    //         if (elems[b].val > elems[a].val)
    //           std::swap(elems[a], elems[b]);

    //     for (int k = 0; k < SPARSE_N; k++) {
    //       sel_vals[v][g][k] = elems[k].val;
    //       sel_idxs[v][g][k] = elems[k].idx;
    //     }
    //   }
    // }

    // // Interleave into one input vector + index array
    // long long interleaved_val[V] = {};
    // int       interleaved_idx[V] = {};
    // for (int g = 0; g < G; g++)
    //   for (int v = 0; v < S; v++)
    //     for (int k = 0; k < SPARSE_N; k++) {
    //       int pos = g * M + v * SPARSE_N + k;
    //       interleaved_val[pos] = sel_vals[v][g][k];
    //       interleaved_idx[pos] = sel_idxs[v][g][k];
    //     }

    // // Pack into VectorType-width bitvector
    // NVUINTW(spec::VectorType::width) packed_input = 0;
    // for (int j = 0; j < V; j++) {
    //   NVUINTW(spec::kIntWordWidth) val = (spec::ScalarType)interleaved_val[j];
    //   packed_input.set_slc(j * spec::kIntWordWidth, val);
    // }

    // // Pack indices
    // NVUINTW(V * spec::kSparseIndexWidth) packed_indices = 0;
    // for (int j = 0; j < V; j++) {
    //   NVUINTW(spec::kSparseIndexWidth) idx = interleaved_idx[j];
    //   packed_indices.set_slc(j * spec::kSparseIndexWidth, idx);
    // }

    // // WRITE INPUT (region 0x6, addr 0)
    // rva_write_tmp.rw = 1;
    // rva_write_tmp.data = packed_input;
    // rva_write_tmp.addr = set_bytes<3>("60_00_00");
    // input_written = rva_write_tmp.data;
    // source.src_vec.push_back(rva_write_tmp);

    // // WRITE SPARSE INDICES (region 0x7, addr 0)
    // rva_write_tmp.rw = 1;
    // rva_write_tmp.data = 0;
    // rva_write_tmp.data.set_slc(0, packed_indices);
    // rva_write_tmp.addr = (0x7u << 20) | (0u << 4);
    // index_written = packed_indices;
    // source.src_vec.push_back(rva_write_tmp);

    // ---------------------------
    // 3) Generate input vector
    // ---------------------------

    // 1. Generate dense random input vector
    NVUINTW(spec::VectorType::width) packed_input = 0;
    for (int j = 0; j < V; j++) {
      NVUINTW(spec::kIntWordWidth) val = nvhls::get_rand<spec::kIntWordWidth>();
      packed_input.set_slc(j * spec::kIntWordWidth, val);
    }

    // 3. Push Input to SRAM (region 0x6)
    rva_write_tmp.rw = 1;
    rva_write_tmp.data = packed_input;
    rva_write_tmp.addr = set_bytes<3>("60_00_00");
    input_written = packed_input;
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
    // for (int v = 0; v < S; v++)
    // {
    //   spec::ActVectorType expected;
    //   for (int i = 0; i < L; i++)
    //   {
    //     long long combined = 0;
    //     for (int s = v * SPARSE_N; s < (v + 1) * SPARSE_N; s++)
    //     {
    //       for (int g = 0; g < G; g++)
    //       {
    //         int pos   = g * M + s;
    //         int w_pos = g * M + interleaved_idx[pos];
    //         long long in_elem = (long long)get_elem(packed_input, pos);
    //         long long w_elem  = (long long)get_elem(weight_written[i], w_pos);
    //         combined += in_elem * w_elem;
    //       }
    //     }
    //     long long scaled = (combined * (long long)spec::kAccumScale) >> spec::kAccumShift;
    //     if (scaled > spec::kActWordMax) scaled = spec::kActWordMax;
    //     else if (scaled < spec::kActWordMin) scaled = spec::kActWordMin;
    //     expected[i] = (spec::ActScalarType)scaled;
    //   }
    //   dest.expected_act_vectors.push_back(expected);
    // }
    // DUT produces S act_port outputs (one per sparse vector). Compute one expected per output.
    for (int v = 0; v < S; v++)
    {
      spec::ActVectorType expected;
      for (int i = 0; i < L; i++)
      {
        long long combined = 0;
        for (int g = 0; g < G; g++) {
          for (int k = 0; k < SPARSE_N; k++) {
            int pos = g * M + v * SPARSE_N + k;
            int w_idx = sel_idxs[i * num_vectors + v][g][k];
            int in_pos = g * M + w_idx;
            long long w_elem  = (long long)get_elem(weight_written[i], pos);
            long long in_elem = (long long)get_elem(packed_input, in_pos);
            combined += w_elem * in_elem;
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

    // // READ SPARSE INDICES
    // rva_write_tmp.rw = 0;
    // rva_write_tmp.addr = (0x7u << 20) | (0u << 4);
    // source.src_vec.push_back(rva_write_tmp);
    // rva_read_tmp.data = index_written;
    // dest.dest_vec.push_back(rva_read_tmp);

    for (int i = 0; i < L; i++)
    {
      rva_write_tmp.rw = 0;
      rva_write_tmp.addr = (0x7u << 20) | (static_cast<uint32_t>(i) << 4);
      source.src_vec.push_back(rva_write_tmp);
      rva_read_tmp.data = index_written[i];
      dest.dest_vec.push_back(rva_read_tmp);
    }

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
