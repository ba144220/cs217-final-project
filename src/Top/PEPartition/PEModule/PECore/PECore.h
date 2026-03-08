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

#ifndef PECORE_H
#define PECORE_H

// SystemC and MatchLib includes
#include <ArbitratedScratchpadDP.h>
#include <nvhls_int.h>
#include <nvhls_module.h>
#include <nvhls_types.h>
#include <nvhls_vector.h>
#include <systemc.h>

// Project includes
#include "AxiSpec.h"
#include "Datapath/Datapath.h"
#include "PECoreSpec.h"
#include "Spec.h"


// PECore module definition
// Please read all comments carefully for implementation details
class PECore : public match::Module {
  static const int kDebugLevel = 4;
  SC_HAS_PROCESS(PECore);

public:

  Connections::In<bool> start;
  Connections::In<spec::StreamType> input_port;
  Connections::In<spec::Axi::SubordinateToRVA::Write> rva_in;
  Connections::Out<spec::Axi::SubordinateToRVA::Read> rva_out;
  Connections::Out<spec::ActVectorType> act_port;
  sc_in<NVUINT32> SC_SRAM_CONFIG;

  // Use weight address width as the address format of PEManager
  PEManager<spec::PE::Weight::kAddressWidth>
      pe_manager[spec::PE::kNumPEManagers];

  // PE configuration registers
  PEConfig pe_config;

  // FSM
  enum FSM {
    IDLE,   // wait for start signal
    PRE,    // pre-computation setup
    MAC,    // MAC computation
    MAC_DRAIN, // drain the MAC pipeline
    SCALE,  // scaling computation
    OUT     // output results
  };
  FSM state;

  // accumulator regs
  spec::AccumVectorType accum_vector [spec::factor];
  spec::ActVectorType act_port_reg [spec::factor];

  // Indicate the Computation part is activated
  bool is_start;

  // while loop control signal (including SRAM I/O)
  // True if need to push out AXI response
  bool w_axi_rsp;
  // RVA input register
  spec::Axi::SubordinateToRVA::Write rva_in_reg;
  // RVA output register
  spec::Axi::SubordinateToRVA::Read rva_out_reg;

  // Output counter
  spec::factorCounterType out_cnt;

  // Single port weight SRAM
  ArbitratedScratchpadDP<
      spec::PE::Weight::kNumBanks,
      spec::PE::Weight::kNumReadPorts,
      spec::PE::Weight::kNumWritePorts,
      spec::PE::Weight::kEntriesPerBank,
      spec::PE::Weight::WordType,
      false,
      true>
      weight_mem;

  // Single port input SRAM
  ArbitratedScratchpadDP<
      spec::PE::Input::kNumBanks,
      spec::PE::Input::kNumReadPorts,
      spec::PE::Input::kNumWritePorts,
      spec::PE::Input::kEntriesPerBank,
      spec::PE::Input::WordType,
      false,
      true>
      input_mem;

  // Weight scratchpad holds indices for sparse weights
  // has same configuration as weight buffer but uses single bit as datatype
  ArbitratedScratchpadDP<
    spec::PE::Index::kNumBanks,
    spec::PE::Index::kNumReadPorts,
    spec::PE::Index::kNumWritePorts,
    spec::PE::Index::kEntriesPerBank,
    spec::PE::Index::WordType,
    false,
    true>
    index_mem;

  // Weight buffer signals
  // Read address for weight buffer
  spec::PE::Weight::Address weight_read_addrs[spec::PE::Weight::kNumReadPorts];
  // Read request valid for weight buffer
  bool weight_read_req_valid[spec::PE::Weight::kNumReadPorts];
  // Write address for weight buffer
  spec::PE::Weight::Address weight_write_addrs[spec::PE::Weight::kNumWritePorts];
  // Write request valid for weight buffer
  bool weight_write_req_valid[spec::PE::Weight::kNumWritePorts];
  // Write data for weight buffer
  spec::PE::Weight::WordType weight_write_data[spec::PE::Weight::kNumWritePorts];
  // Read acknowledge for weight buffer
  bool weight_read_ack[spec::PE::Weight::kNumReadPorts];
  // Write acknowledge for weight buffer
  bool weight_write_ack[spec::PE::Weight::kNumWritePorts];
  // Read ready for weight buffer
  bool weight_read_ready[spec::PE::Weight::kNumReadPorts];
  // Read data output for weight buffer
  spec::PE::Weight::WordType
      weight_port_read_out[spec::PE::Weight::kNumReadPorts];
  // Read data valid for weight buffer
  bool weight_port_read_out_valid[spec::PE::Weight::kNumReadPorts];

  // Input Buffer signals
  // Read address for input buffer
  spec::PE::Input::Address input_read_addrs[spec::PE::Input::kNumReadPorts];
  // Read request valid for input buffer
  bool input_read_req_valid[spec::PE::Input::kNumReadPorts];
  // Write address for input buffer
  spec::PE::Input::Address input_write_addrs[spec::PE::Input::kNumWritePorts];
  // Write request valid for input buffer
  bool input_write_req_valid[spec::PE::Input::kNumWritePorts];
  // Write data for input buffer
  spec::PE::Input::WordType input_write_data[spec::PE::Input::kNumWritePorts];
  // Read acknowledge for input buffer
  bool input_read_ack[spec::PE::Input::kNumReadPorts];
  // Write acknowledge for input buffer
  bool input_write_ack[spec::PE::Input::kNumWritePorts];
  // Read ready for input buffer
  bool input_read_ready[spec::PE::Input::kNumReadPorts];
  // Read data output for input buffer
  spec::PE::Input::WordType input_port_read_out[spec::PE::Input::kNumReadPorts];
  // Read data valid for input buffer
  bool input_port_read_out_valid[spec::PE::Input::kNumReadPorts];

  // Index Buffer signals 
  spec::PE::Index::Address index_read_addrs[spec::PE::Index::kNumReadPorts];
  bool index_read_req_valid[spec::PE::Index::kNumReadPorts];
  spec::PE::Index::Address index_write_addrs[spec::PE::Index::kNumWritePorts];
  bool index_write_req_valid[spec::PE::Index::kNumWritePorts];
  spec::PE::Index::WordType index_write_data[spec::PE::Index::kNumWritePorts];
  bool index_read_ack[spec::PE::Index::kNumReadPorts];
  bool index_write_ack[spec::PE::Index::kNumWritePorts];
  bool index_read_ready[spec::PE::Index::kNumReadPorts];
  spec::PE::Index::WordType index_port_read_out[spec::PE::Index::kNumReadPorts];
  bool index_port_read_out_valid[spec::PE::Index::kNumReadPorts];

  // Registered SRAM read outputs — breaks the combinational feedback path
  // by decoupling RunMac from the current iteration's BufferAccess.
  // RunMac reads from these; they are updated after RunMac each iteration.
  spec::PE::Weight::WordType reg_weight_read_out[spec::PE::Weight::kNumReadPorts];
  spec::PE::Input::WordType  reg_input_read_out[spec::PE::Input::kNumReadPorts];
  spec::PE::Index::WordType  reg_index_read_out[spec::PE::Index::kNumReadPorts];

  // Constructor
  PECore(sc_module_name nm) :
      match::Module(nm),
      start("start"),
      input_port("input_port"),
      rva_in("rva_in"),
      rva_out("rva_out"),
      act_port("act_port"),
      SC_SRAM_CONFIG("SRAM_CONFIG") {
    SC_THREAD(PECoreRun);              // Main PECore process
    sensitive << clk.pos();            // Sensitive to positive clock edge
    async_reset_signal_is(rst, false); // async reset active low

    /////////////////////////////////////////////////////////////////
    // We named our reset signal "rst" here for compatibility purposes,
    // but please know that this is NOT ideal in industry practice.
    // Conventions would prefer that you use clearer names such as
    // "arst_b" (for *async* reset *bar*).
    /////////////////////////////////////////////////////////////////
  } // PECore constructor

  // Reset module
  void Reset() {
    state    = IDLE; // reset state
    is_start = 0;    // reset start signal
    out_cnt = 0;
    for (unsigned i = 0; i < spec::PE::kNumPEManagers; i++) {
      pe_manager[i].Reset(); // reset PE manager counters
    }
    pe_config.Reset(); // reset PE configuration registers
    ResetAccum();      // reset accumulator registers
    ResetPorts();      // reset input/output ports
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Weight::kNumReadPorts; i++) {
      reg_weight_read_out[i] = 0;
    }
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Input::kNumReadPorts; i++) {
      reg_input_read_out[i] = 0;
    }
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Index::kNumReadPorts; i++) {
      reg_index_read_out[i] = 0;
    }
  } // Reset

  // Reset input/output ports
  void ResetPorts() {
    start.Reset();
    input_port.Reset();
    rva_in.Reset();
    rva_out.Reset();
    act_port.Reset();
  } // ResetPorts

  // Reset accumulator registers
  void ResetAccum() {
    #pragma hls_unroll yes
    for (int i = 0; i < spec::factor; i++) {
      accum_vector[i] = 0;
    }
    #pragma hls_unroll yes
    for (int i = 0; i < spec::factor; i++) {
      act_port_reg[i] = 0;
    }
  } // ResetAccum

  // Reset SRAM buffer interface signals
  void ResetBufferInputs() {

    // Reset all read ports for weight buffer
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Weight::kNumReadPorts; i++) {
      weight_read_addrs[i]     = 0;
      weight_read_req_valid[i] = 0;
      weight_read_ready[i]     = 0;
    }

    // Reset all write ports for weight buffer even though only one is used
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Weight::kNumWritePorts; i++) {
      weight_write_addrs[i]     = 0;
      weight_write_req_valid[i] = 0;
      weight_write_data[i]      = 0;
    }

    // Reset all read ports for input buffer even though only one is used
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Input::kNumReadPorts; i++) {
      input_read_addrs[i]     = 0;
      input_read_req_valid[i] = 0;
      input_read_ready[i]     = 0;
    }

    // Reset all write ports for input buffer even though only one is used
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Input::kNumWritePorts; i++) {
      input_write_addrs[i]     = 0;
      input_write_req_valid[i] = 0;
      input_write_data[i]      = 0;
    }

    // Reset all index ports
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Index::kNumReadPorts; i++) {
      index_read_addrs[i]     = 0;
      index_read_req_valid[i] = 0;
      index_read_ready[i]     = 0;
    }
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Index::kNumWritePorts; i++) {
      index_write_addrs[i]     = 0;
      index_write_req_valid[i] = 0;
      index_write_data[i]      = 0;
    }
  } // ResetBufferInputs

  void DecodeAxiWrite(const spec::Axi::SubordinateToRVA::Write &rva_in_reg)
  {
    NVUINT4 tmp = nvhls::get_slc<4>(rva_in_reg.addr, 20);
    NVUINT16 local_index = nvhls::get_slc<16>(rva_in_reg.addr, 4);
    //NVUINT32 addr = nvhls::get_slc<32>(rva_in_reg.addr, 0);

    switch (tmp)
    {
    case 0x4:
    { // PEconfig
      switch (local_index)
      {
      case 0x1:
      {
        // NVUINTW(spec::VectorType::width) config = rva_in_reg.data.slc<spec::VectorType::width>(0);
        // config[48] = 0;
        // pe_config.PEConfigWrite(config);

        pe_config.PEConfigWrite(rva_in_reg.data);
        break;
      }
      case 0x2:
      { // manager 0 config
        pe_manager[0].PEManagerWrite(rva_in_reg.data);
        break;
      }
      default:
      {
        break;
      }
      }
      break;
    }
    case 0x5:
    { // Weight Buffer
      weight_write_addrs[0] = local_index;
      weight_write_req_valid[0] = 1;
      weight_write_data[0] = rva_in_reg.data;
      break;
    }
    case 0x6:
    { // Input Buffer (lock datapath)
      input_write_addrs[0] = local_index;
      input_write_req_valid[0] = 1;
      input_write_data[0] = rva_in_reg.data;
      break;
    }
    case 0x7:
    { // Index Buffer
      index_write_addrs[0] = local_index;
      index_write_req_valid[0] = 1;

      // rva_in is wider than the memory so need to slice
      index_write_data[0] = rva_in_reg.data.slc<spec::PE::Index::WordType::width>(0);
      break;
    }
    default:
    {
      break;
    }
    }
  }

  void DecodeAxiRead(const spec::Axi::SubordinateToRVA::Write &rva_in_reg)
  {
    NVUINT4 tmp = nvhls::get_slc<4>(rva_in_reg.addr, 20);
    NVUINT16 local_index = nvhls::get_slc<16>(rva_in_reg.addr, 4);

    // Set Push Response
    w_axi_rsp = 1;
    rva_out_reg.data = 0;

    switch (tmp)
    {
    case 0x3:
    { // Write implemented inside PEModule
      rva_out_reg.data = SC_SRAM_CONFIG.read();
      break;
    }
    case 0x4:
    { // PEconfig
      switch (local_index)
      {
      case 0x1:
      {
        pe_config.PEConfigRead(rva_out_reg.data);
        break;
      }
      case 0x2:
      { // manager 0 config
        pe_manager[0].PEManagerRead(rva_out_reg.data);
        break;
      }
      default:
      {
        break;
      }
      }
      break;
    }
    case 0x5:
    { // Weight Buffer
      // w_axir_weight = 1;
      weight_read_addrs[0] = local_index;
      weight_read_req_valid[0] = 1;
      weight_read_ready[0] = 1;
      break;
    }
    case 0x6:
    { // Input Buffer (lock datapath)
      // w_axir_input = 1;
      input_read_addrs[0] = local_index;
      input_read_req_valid[0] = 1;
      input_read_ready[0] = 1;
      break;
    }
    case 0x7:
    { // Index Buffer
      index_read_addrs[0] = local_index;
      index_read_req_valid[0] = 1;
      index_read_ready[0] = 1;
      break;
    }
    default:
    {
      break;
    }
    }
  }

  void Initialize()
  {
    ResetBufferInputs();
    w_axi_rsp = 0;
  }

  void DecodeAxi()
  {
    if (rva_in.PopNB(rva_in_reg))
    {
      // w_axi_req = 1;
      CDCOUT(sc_time_stamp() << " PECore: " << name() << "RVA Pop " << endl, kDebugLevel);
      if (rva_in_reg.rw)
      {
        DecodeAxiWrite(rva_in_reg);
      }
      else
      {
        DecodeAxiRead(rva_in_reg);
      }
    }
  }

  void RunFSM()
  {
    // Can do FSM only when and no Axi on input
    // Can only move forward to computation if is_start = 1
    // Can only pop message from GB buffer in IDLE state

    switch (state)
    {
    case IDLE:
    {
      spec::StreamType input_port_reg;
      if (input_port.PopNB(input_port_reg))
      {
        NVUINT4 m_index = input_port_reg.index;
        input_write_addrs[0] = pe_manager[m_index].GetInputAddr(input_port_reg.logical_addr);
        input_write_req_valid[0] = 1;
        input_write_data[0] = input_port_reg.data;
      }
      break;
    }
    case PRE:
    {
      // if next state is mac, prefetch data
      NVUINT4 m_index = pe_config.ManagerIndex();
      if (!(pe_manager[m_index].zero_active && pe_config.is_zero_first))
      {
        spec::PE::Weight::Address weight_base;      
        weight_base = pe_manager[m_index].GetWeightAddr(pe_config.InputIndex(), pe_config.OutputIndex(), 0);
#pragma hls_unroll yes
        for (int i = 0; i < spec::kNumVectorLanes; i++)
        {
          weight_read_addrs[i] = weight_base + i;
          weight_read_req_valid[i] = 1;
          weight_read_ready[i] = 1;
        }

        // set index SRAM read if sparse
        if (pe_config.is_sparse){
          spec::PE::Index::Address index_base;      
          index_base = pe_manager[m_index].GetIndexAddr(pe_config.InputIndex(), pe_config.OutputIndex(), 0);
#pragma hls_unroll yes
          for (int i = 0; i < spec::kNumVectorLanes; i++)
          {
            index_read_addrs[i] = index_base + i;
            index_read_req_valid[i] = 1;
            index_read_ready[i] = 1;
          }
        }
      
        // set input SRAM read
        input_read_ready[0] = 1;
        input_read_addrs[0] = pe_manager[m_index].GetInputAddr(pe_config.InputIndex());
        input_read_req_valid[0] = 1;


        // DEBUG
        CDCOUT(sc_time_stamp() <<  " [SRAM-REQ] Addr: " << hex << weight_base << dec << endl, kDebugLevel);
        
        break;
      }
    }
    case MAC:
    {
      NVUINT4 m_index = pe_config.ManagerIndex();

      // Do MAC (Datapath)
      // set weight SRAM read
      spec::PE::Weight::Address weight_base;      
      weight_base = pe_manager[m_index].GetWeightAddr(pe_config.InputIndex(), pe_config.OutputIndex(), 0);
#pragma hls_unroll yes
      for (int i = 0; i < spec::kNumVectorLanes; i++)
      {
        weight_read_addrs[i] = weight_base + i;
        weight_read_req_valid[i] = 1;
        weight_read_ready[i] = 1;
      }

      // set index SRAM read if sparse
      if (pe_config.is_sparse){
        spec::PE::Index::Address index_base;      
        index_base = pe_manager[m_index].GetIndexAddr(pe_config.InputIndex(), pe_config.OutputIndex(), 0);
#pragma hls_unroll yes
        for (int i = 0; i < spec::kNumVectorLanes; i++)
        {
          index_read_addrs[i] = index_base + i;
          index_read_req_valid[i] = 1;
          index_read_ready[i] = 1;
        }
      }
      
      // set input SRAM read
      input_read_ready[0] = 1;
      input_read_addrs[0] = pe_manager[m_index].GetInputAddr(pe_config.InputIndex());
      input_read_req_valid[0] = 1;

      // DEBUG
      CDCOUT(sc_time_stamp() <<  " [SRAM-REQ] Addr: " << hex << weight_base << dec << endl, kDebugLevel);

      break;
    }

    case MAC_DRAIN:
    {
      break;
    }

    case SCALE:
    {
      break;
    }
    case OUT:
    {
      break;
    }

    default:
    {
      break;
    }
    }
  }

  void BufferAccess()
  {
    weight_mem.run(
        weight_read_addrs,
        weight_read_req_valid,
        weight_write_addrs,
        weight_write_req_valid,
        weight_write_data,
        weight_read_ack,
        weight_write_ack,
        weight_read_ready,
        weight_port_read_out,
        weight_port_read_out_valid);
    input_mem.run(
        input_read_addrs,
        input_read_req_valid,
        input_write_addrs,
        input_write_req_valid,
        input_write_data,
        input_read_ack,
        input_write_ack,
        input_read_ready,
        input_port_read_out,
        input_port_read_out_valid);
    index_mem.run(
        index_read_addrs,
        index_read_req_valid,
        index_write_addrs,
        index_write_req_valid,
        index_write_data,
        index_read_ack,
        index_write_ack,
        index_read_ready,
        index_port_read_out,
        index_port_read_out_valid);
  }

  void UpdateSRAMRegisters()
  {
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Weight::kNumReadPorts; i++) {
      reg_weight_read_out[i] = weight_port_read_out[i];
    }
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Input::kNumReadPorts; i++) {
      reg_input_read_out[i] = input_port_read_out[i];
    }
#pragma hls_unroll yes
    for (unsigned i = 0; i < spec::PE::Index::kNumReadPorts; i++) {
      reg_index_read_out[i] = index_port_read_out[i];
    }
  }

  void RunMac()
  {
    if (state == MAC || state == MAC_DRAIN)
    {
      // DEBUG
      CDCOUT(sc_time_stamp() <<  " [MAC-CHECK] Valid: " << weight_port_read_out_valid[0] 
             << " Weights: " << hex << reg_weight_read_out[0] << dec << endl, kDebugLevel);
      CDCOUT(sc_time_stamp() <<  " [MAC-CHECK] Valid: " << input_port_read_out_valid[0] 
             << " Input: " << hex << reg_input_read_out[0] << dec << endl, kDebugLevel);
      CDCOUT(sc_time_stamp() <<  " [MAC-CHECK] Valid: " << index_port_read_out_valid[0] 
             << " Index: " << hex << reg_index_read_out[0] << dec << endl, kDebugLevel);

      spec::VectorType dp_in0[spec::kNumVectorLanes]; // weight lanes
      spec::VectorType dp_in1; // input vector
      spec::IndexVectorType index[spec::kNumVectorLanes]; // index for sparse weights
      spec::AccumVectorType dp_out[spec::factor]; // Datapath output 
      
#pragma hls_unroll yes
        for (int i = 0; i < spec::kNumVectorLanes; i++)
        {
          dp_in0[i] = reg_weight_read_out[i];
        }
#pragma hls_unroll yes
        for (int i = 0; i < spec::kNumVectorLanes; i++)
        {
          index[i] = reg_index_read_out[i];
        }
      
      dp_in1 = reg_input_read_out[0];

      Datapath(dp_in0, dp_in1, index, dp_out, pe_config.is_sparse);

#pragma hls_unroll yes
      for (int f = 0; f < spec::factor; f++)
      {
        accum_vector[f] = dp_out[f];
        // DEBUG
        CDCOUT(sc_time_stamp() <<  " [MAC-CHECK] OUT: "  << hex << accum_vector[f] << dec << endl, kDebugLevel);
      }
    }
  }

  void RunScale()
  {
    if (state == SCALE)
    {
      NVUINT8 scale = spec::kAccumScale;
      NVUINT8 right_shift = spec::kAccumShift;
#pragma hls_unroll yes
      for (int f = 0; f < spec::factor; f++) {
        // DEBUG
        CDCOUT(sc_time_stamp() <<  " [SCALE-CHECK-PRE] Data["<<f<<"]: "  << hex << accum_vector[f] << dec << endl, kDebugLevel);
#pragma hls_unroll yes
        for (int i = 0; i < spec::kNumVectorLanes; i++)
        {
          spec::AccumScalarType scaled = (accum_vector[f][i] * scale) >> right_shift;

          // Do overflow checking and cutting
          if (scaled > spec::kActWordMax)
          {
            scaled = spec::kActWordMax;
          }
          else if (scaled < spec::kActWordMin)
          {
            scaled = spec::kActWordMin;
          }
          act_port_reg[f][i] = scaled;
        }

        // DEBUG
        CDCOUT(sc_time_stamp() <<  " [SCALE-CHECK-POST] Data["<<f<<"]: "  << hex << act_port_reg[f] << dec << endl, kDebugLevel);

        // if not sparse, only f == 0 contains valid output, save power.
        if (!pe_config.is_sparse)
          break;
      }
    }
  }

  void PushOutput()
  {
    if (state == OUT)
    {
      CDCOUT(sc_time_stamp() << " [PUSH-OUTPUT] Count: " << out_cnt << " Value = " << hex << act_port_reg[out_cnt] << endl, kDebugLevel);
      act_port.Push(act_port_reg[out_cnt]);
    }
  }

  void PushAxiRsp()
  {
    if (w_axi_rsp)
    {
      // DEBUG
      bool found_data = false;

      // process read rsp from SRAM
      if (weight_port_read_out_valid[0])
      {
        rva_out_reg.data = weight_port_read_out[0].to_rawbits();
        found_data = true;
      }
      // MERGE SCALE
      else if (input_port_read_out_valid[0])
      {
        rva_out_reg.data = input_port_read_out[0].to_rawbits();
        found_data = true;
      }

      else if (index_port_read_out_valid[0])
      {
        rva_out_reg.data = index_port_read_out[0].to_rawbits();
        found_data = true;
      }

      // DEBUG
      CDCOUT(sc_time_stamp() <<  " [AXI-RSP] Pushing. DataValid: " 
             << found_data << " Data: " << hex << rva_out_reg.data << dec << endl, kDebugLevel);

      rva_out.Push(rva_out_reg);
    }
  }

  // Update FSM State and PE_config counters
  void UpdateFSM()
  {
    FSM next_state;
    switch (state)
    {
    case IDLE:
    {
      // Check start signal only in IDLE state
      bool start_reg;
      is_start = 0; // reset is_start
      if (start.PopNB(start_reg)) {
        is_start = pe_config.is_valid && start_reg;
        CDCOUT(sc_time_stamp() << " PECore: " << name() << " Start" << endl, kDebugLevel);
      }
      next_state = is_start ? PRE : IDLE;
      break;
    }
    case PRE:
    {
      ResetAccum();
      NVUINT4 m_index = pe_config.ManagerIndex();
      if (pe_manager[m_index].zero_active && pe_config.is_zero_first)
      {
        // skip MAC
        next_state = SCALE;
      }
      else
      {
        NVUINT4 m_index = pe_config.ManagerIndex();
        bool is_input_end = 0;
        pe_config.UpdateInputCounter(pe_manager[m_index].num_input, is_input_end);

        if (is_input_end)
        {
          next_state = MAC_DRAIN;
        } else
        {
          next_state = MAC;
        }
      }
      break;
    }

    case MAC:
    {
      // DEBUG
      CDCOUT(sc_time_stamp() <<  " [FSM-UPDATE] Valid check: " << weight_port_read_out_valid[0] << endl, kDebugLevel);
      
      NVUINT4 m_index = pe_config.ManagerIndex();
      bool is_input_end = 0;
      pe_config.UpdateInputCounter(pe_manager[m_index].num_input, is_input_end);
      if (is_input_end)
      {
        next_state = MAC_DRAIN;
      }
      else
      {
        next_state = MAC;
      }
      break;
    }

    case MAC_DRAIN:
    {
      next_state = SCALE;
      break;
    }
    case SCALE:
    {
      next_state = OUT;
      break;
    }

    case OUT:
    {
      // Multi-cycle OUT, note that if multiply is sparse, we increment the output counters spec::factor times MAC, before moving to the next output.
      // we push one result to the activation channel every cycle we stay in OUT.
      bool is_output_end = 0;
      pe_config.UpdateManagerCounter(is_output_end);
      if (pe_config.is_sparse && (out_cnt < (spec::factor-1)))
      {
        CDCOUT(sc_time_stamp() << " PECore OUT count = " << out_cnt << endl, kDebugLevel);
        out_cnt += 1;
        next_state = OUT;
      }
      else 
      {
        if (is_output_end)
        {
          next_state = IDLE;
          CDCOUT(sc_time_stamp() << " PECore Finish" << endl, kDebugLevel);
        }
        else
        {
          next_state = PRE;
          CDCOUT(sc_time_stamp() << " PECore next state = " << next_state << endl, kDebugLevel);
        }
        out_cnt = 0;
      }
      break;
    }
    default:
    {
      next_state = IDLE; // Minor fix 02262019
      break;
    }
    }

    // DEBUG
    if (state != next_state) {
      CDCOUT(sc_time_stamp() <<  " [FSM] " 
             << state << " -> " << next_state << endl, kDebugLevel);
    }
    state = next_state;
  }

  void PECoreRun()
  {
    Reset();

#pragma hls_pipeline_init_interval 1
    while (1) {
      Initialize();

      // Decode AXI requests with highest priority (mutually exclusive with FSM)
      if (rva_in.PopNB(rva_in_reg)) {
        CDCOUT(sc_time_stamp() << " PECore: " << name() << "RVA Pop " << endl, kDebugLevel);
        if (rva_in_reg.rw) {
          DecodeAxiWrite(rva_in_reg);
        } else {
          DecodeAxiRead(rva_in_reg);
        }
        BufferAccess();
      } else {
        // Only run FSM when no AXI request is pending
        // Can only pop message from GB buffer in IDLE state (handled in RunFSM)
        // Can only move forward to computation if is_start = 1 (handled in UpdateFSM)

        // DEBUG
        CDCOUT(sc_time_stamp() <<  " [FSM-Loop] State: " << state << endl, 5);

        RunFSM();
        BufferAccess();
        RunMac();
        UpdateSRAMRegisters();
        RunScale();
        PushOutput();
        UpdateFSM();
      }
      PushAxiRsp();

      wait();
    }
  }
};
#endif
