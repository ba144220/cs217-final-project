// Copyright 2026 Stanford University
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// ============================================================================ 
// Test Application for design_top on AWS F2 FPGA
// ============================================================================ 
// This application tests the design_top AXI interface on an AWS F2 instance.
// It mimics the SystemVerilog testbench (verif/tests/design_top_base_test.sv)
// to run a 2:4 sparse test across 3 phases (sparse_n=4, 2, 1).
//
// Test steps:
//  (a) Initialize FPGA and PCI interface.
//  (b) Load input vectors and weight rows.
//  (c) Run 3 compute phases with different sparsity settings.
//  (d) Verify output results and read performance counters.
// ============================================================================ 

#include "design_top.h"
#include <fpga_mgmt.h>
#include <fpga_pci.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// #define DEBUG

// ============================================================================ 
// Low-level MMIO Functions
// ============================================================================ 

int ocl_wr32(int bar_handle, uint16_t addr, uint32_t data) {
  if (fpga_pci_poke(bar_handle, addr, data)) {
    fprintf(stderr, "ERROR: MMIO write failed at addr=0x%04x\n", addr);
    return 1;
  }
  return 0;
}

int ocl_rd32(int bar_handle, uint16_t addr, uint32_t* data) {
  if (fpga_pci_peek(bar_handle, addr, data)) {
    fprintf(stderr, "ERROR: MMIO read failed at addr=0x%04x\n", addr);
    return 1;
  }
  return 0;
}

// ============================================================================ 
// Top-level AXI Interface Functions
// ============================================================================ 

/**
 * @brief Send an AXI write command to the FPGA.
 *
 * Mimics the 'top_write' task in the SystemVerilog testbench.
 */
int top_write(int bar_handle, const AxiWriteCommand* write_command) {
    uint64_t transfer_addr_full = ((uint64_t)write_command->addr << 10);
    uint32_t transfer_addr[LOOP_TOP_AXI_AW] = {0};

    transfer_addr[0] = transfer_addr_full & 0xFFFFFFFF;
    transfer_addr[1] = (transfer_addr_full >> 32) & 0x3FFFF; // 18 bits

    // Write address to AW channel
    for (int i = 0; i < LOOP_TOP_AXI_AW; i++) {
        if (ocl_wr32(bar_handle, ADDR_TOP_AXI_AW_START + i * 4, transfer_addr[i])) {
            return 1;
        }
    }

    usleep(10); // Small delay

    // Write data to W channel
    uint32_t transfer_data[LOOP_TOP_AXI_W] = {0};
    transfer_data[0] = write_command->data[0];
    transfer_data[1] = write_command->data[1];
    transfer_data[2] = write_command->data[2];
    transfer_data[3] = write_command->data[3];
    transfer_data[4] = 0x1FFFF; // Strobe

    for (int i = 0; i < LOOP_TOP_AXI_W; i++) {
        if (ocl_wr32(bar_handle, ADDR_TOP_AXI_W_START + i * 4, transfer_data[i])) {
            return 1;
        }
    }
    return 0;
}


/**
 * @brief Send an AXI read command and retrieve data from the FPGA.
 *
 * Mimics the 'top_read' task in the SystemVerilog testbench.
 */
int top_read(int bar_handle, AxiReadCommand* read_command) {
    uint64_t transfer_addr_full = ((uint64_t)read_command->addr << 10);
    uint32_t transfer_addr[LOOP_TOP_AXI_AR] = {0};

    transfer_addr[0] = transfer_addr_full & 0xFFFFFFFF;
    transfer_addr[1] = (transfer_addr_full >> 32) & 0x3FFFF; // 18 bits

    // Write address to AR channel
    for (int i = 0; i < LOOP_TOP_AXI_AR; i++) {
      //data sent
        if (ocl_wr32(bar_handle, ADDR_TOP_AXI_AR_START + i * 4, transfer_addr[i])) {
            return 1;
        }
    }

    usleep(10); // Small delay

    // Read data from R channel
    uint32_t transfer_data[LOOP_TOP_AXI_R] = {0};
    for (int i = 0; i < LOOP_TOP_AXI_R; i++) {
        if (ocl_rd32(bar_handle, ADDR_TOP_AXI_R_START + i * 4, &transfer_data[i])) {
            return 1;
        }
    }

    // Unpack data (141 bits total, data is in bits 137:10)
    read_command->data[0] = (transfer_data[0] >> 10) | ((transfer_data[1] & 0x3FF) << 22);
    read_command->data[1] = (transfer_data[1] >> 10) | ((transfer_data[2] & 0x3FF) << 22);
    read_command->data[2] = (transfer_data[2] >> 10) | ((transfer_data[3] & 0x3FF) << 22);
    read_command->data[3] = (transfer_data[3] >> 10) | ((transfer_data[4] & 0x3FF) << 22);


    // Verify data
    if (memcmp(read_command->data, read_command->expected_read_data, sizeof(read_command->data)) != 0) {
        fprintf(stderr, "\nRead data vs expected data mismatch!\n");
        fprintf(stderr, "  Address: 0x%X\n", read_command->addr);
        fprintf(stderr, "  Read:      0x%08X_%08X_%08X_%08X\n", read_command->data[3], read_command->data[2], read_command->data[1], read_command->data[0]);
        fprintf(stderr, "  Expected:  0x%08X_%08X_%08X_%08X\n", read_command->expected_read_data[3], read_command->expected_read_data[2], read_command->expected_read_data[1], read_command->expected_read_data[0]);
        return 1; // Mismatch
    } else {
        printf("Read value matches the expected = 0x%08X_%08X_%08X_%08X at 0x%X\n", read_command->data[3], read_command->data[2], read_command->data[1], read_command->data[0], read_command->addr);
    }

    return 0; // Success
}


// ============================================================================ 
// Main Test Application
// ============================================================================ 

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("Usage: %s <slot_id>\n", argv[0]);
    return 1;
  }

  int slot_id    = atoi(argv[1]);
  int bar_handle = -1;
  int rc         = 0;

  // ========================================================================= 
  // 1. Initialization and Attachment
  // ========================================================================= 
  if (fpga_mgmt_init() != 0) {
    fprintf(stderr, "Failed to initialize fpga_mgmt\n");
    return 1;
  }

  if (fpga_pci_attach(slot_id, FPGA_APP_PF, APP_PF_BAR0, 0, &bar_handle)) {
    fprintf(stderr, "fpga_pci_attach failed\n");
    return 1;
  }
  printf("---- System Initialization (bar_handle: %d) ----\n", bar_handle);

  // =========================================================================
  // 2:4 Sparse Test — 3 phases: sparse_n=4, sparse_n=2, sparse_n=1
  // =========================================================================
  printf("\n---- Running 2:4 Sparse Test ----\n");

  uint32_t interrupt_cycles = 0;
  uint32_t compute_cycles = 0;
  AxiWriteCommand wr;
  AxiReadCommand rd;
  AxiWriteCommand deadbeef = {0x34500F00, {0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF}};

  // =========================================================================
  // Load input vectors to GB large buffer (4 slots)
  // =========================================================================
  wr = (AxiWriteCommand){0x33500000, {0x761D3767, 0x5D0340C6, 0x3652115C, 0x298E1EFC}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33500100, {0xD6E7F801, 0x92A3B4C5, 0x5E6F7081, 0x1A2B3C4D}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33500200, {0xC3D2E1F0, 0x8796A5B4, 0x4B5A6978, 0x0F1E2D3C}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33500300, {0xABCDEF01, 0x23456789, 0xABCDEF01, 0x12345678}};
  if (top_write(bar_handle, &wr)) rc = 1;

  // =========================================================================
  // Load 16 weight rows to PE weight memory
  // =========================================================================
  wr = (AxiWriteCommand){0x34500000, {0x88E1D68C, 0x6BD421D7, 0x5C7F3202, 0xC7427867}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500010, {0x5EC23966, 0xA174272E, 0x21E7A2FD, 0xD0319B6C}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500020, {0x178B1B85, 0xA331DDE2, 0xB8E9DD33, 0x5781547C}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500030, {0x8D22BBEB, 0x4E92D920, 0x04BCB961, 0x4C8C4B83}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500040, {0xC5BFA479, 0x0DC7A487, 0xA9D9B720, 0x67AD5414}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500050, {0x4A09CF2D, 0x0292B32C, 0xD70083F7, 0x69AB46F7}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500060, {0x27208FCB, 0xD103A7F4, 0x9B261E3F, 0x161F6574}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500070, {0xE1356000, 0xED6A7A4A, 0xB2819ED0, 0xAABCB5EF}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500080, {0xA9695EE4, 0xC59C9EC4, 0x5D2D4CDA, 0xF6D7D941}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34500090, {0x3E0DFD81, 0x7F151973, 0xF78E9E7F, 0x17899ACB}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x345000A0, {0x4E3AD635, 0xACC64781, 0x69A343A4, 0xFCFD96D1}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x345000B0, {0x58371BA5, 0x8582459D, 0xE065D484, 0x5C0F148D}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x345000C0, {0x1E5515A8, 0xA96684FC, 0xB30AE0F6, 0xCC77DBF7}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x345000D0, {0xDF439320, 0xC97FD011, 0x13F2CD9D, 0xC5AA4918}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x345000E0, {0x2C4EE908, 0x520BE5B5, 0x72129DD4, 0xB8E6F69A}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x345000F0, {0xAE2D9CD6, 0x679295D0, 0xDFD4E551, 0x38B305DE}};
  if (top_write(bar_handle, &wr)) rc = 1;

  // =========================================================================
  // Phase 1: sparse_n = 4 (1 output vector)
  // =========================================================================
  printf("\n--- Phase 1: sparse_n=4 ---\n");
  wr = (AxiWriteCommand){0x33400010, {0x00000001, 0x00400001, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34400020, {0x100, 0x0, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34800020, {0x4030, 0x0, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34400010, {0x00000001, 0x00040101, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34800010, {0x02000001, 0x00000001, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33700010, {0x00000001, 0x01010100, 0x00010001, 0x00000004}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33000010, {0x0, 0x0, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  for (int i = 0; i < 20; i++) {
      if (top_write(bar_handle, &deadbeef)) rc = 1;
  }

  if (ocl_rd32(bar_handle, ADDR_TOP_COMPUTE, &compute_cycles)) rc = 1;
  printf("Phase 1 compute cycles = %u\n", compute_cycles);

  printf("\n--- Verifying Phase 1 (1 output) ---\n");
  rd = (AxiReadCommand){0x33500400, {0}, {0x353c3035, 0x46363833, 0x32443b44, 0x4c3e3149}};
  if (top_read(bar_handle, &rd)) rc = 1;

  // =========================================================================
  // Phase 2: sparse_n = 2 (2 output vectors)
  // =========================================================================
  printf("\n--- Phase 2: sparse_n=2 ---\n");
  wr = (AxiWriteCommand){0x34400010, {0x00000001, 0x00020101, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34800010, {0x02000001, 0x00000002, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33700010, {0x00000001, 0x01010100, 0x00010001, 0x00000002}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33000010, {0x0, 0x0, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  for (int i = 0; i < 20; i++) {
      if (top_write(bar_handle, &deadbeef)) rc = 1;
  }

  if (ocl_rd32(bar_handle, ADDR_TOP_COMPUTE, &compute_cycles)) rc = 1;
  printf("Phase 2 compute cycles = %u\n", compute_cycles);

  printf("\n--- Verifying Phase 2 (2 outputs) ---\n");
  rd = (AxiReadCommand){0x33500400, {0}, {0x2a302729, 0x392b2a24, 0x29372f37, 0x402d253c}};
  if (top_read(bar_handle, &rd)) rc = 1;
  rd = (AxiReadCommand){0x33500500, {0}, {0x2f362e38, 0x2f2f3437, 0x25323036, 0x36472d3c}};
  if (top_read(bar_handle, &rd)) rc = 1;

  // =========================================================================
  // Phase 3: sparse_n = 1 (4 output vectors)
  // =========================================================================
  printf("\n--- Phase 3: sparse_n=1 ---\n");
  wr = (AxiWriteCommand){0x34400010, {0x00000001, 0x00010101, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x34800010, {0x02000001, 0x00000004, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33700010, {0x00000001, 0x01010100, 0x00010001, 0x00000001}};
  if (top_write(bar_handle, &wr)) rc = 1;
  wr = (AxiWriteCommand){0x33000010, {0x0, 0x0, 0x0, 0x0}};
  if (top_write(bar_handle, &wr)) rc = 1;
  for (int i = 0; i < 150; i++) {
      if (top_write(bar_handle, &deadbeef)) rc = 1;
  }

  if (ocl_rd32(bar_handle, ADDR_TOP_COMPUTE, &compute_cycles)) rc = 1;
  printf("Phase 3 compute cycles = %u\n", compute_cycles);

  printf("\n--- Verifying Phase 3 (4 outputs) ---\n");
  rd = (AxiReadCommand){0x33500400, {0}, {0x151b171b, 0x261c2112, 0x1c211e1e, 0x2820102c}};
  if (top_read(bar_handle, &rd)) rc = 1;
  rd = (AxiReadCommand){0x33500500, {0}, {0x18151421, 0x1b202317, 0x1525251e, 0x222a1422}};
  if (top_read(bar_handle, &rd)) rc = 1;
  rd = (AxiReadCommand){0x33500600, {0}, {0x1a1b1619, 0x11221413, 0x1d161926, 0x24160a29}};
  if (top_read(bar_handle, &rd)) rc = 1;
  rd = (AxiReadCommand){0x33500700, {0}, {0x23211721, 0x201c2521, 0x1e232c18, 0x2f2b1c27}};
  if (top_read(bar_handle, &rd)) rc = 1;

  printf("\n--- Verifying input preserved ---\n");
  rd = (AxiReadCommand){0x33500000, {0}, {0x761D3767, 0x5D0340C6, 0x3652115C, 0x298E1EFC}};
  if (top_read(bar_handle, &rd)) rc = 1;

  // =========================================================================
  // Read Performance Counters
  // =========================================================================
  if (ocl_rd32(bar_handle, ADDR_TOP_INTERRUPT, &interrupt_cycles)) rc = 1;
  printf("\nInterrupt cycles       = %u\n", interrupt_cycles);

  if (interrupt_cycles <= 10) {
      fprintf(stderr, "ERROR: Interrupt cycles lesser than expected! Interrupt cycles = %u\n", interrupt_cycles);
      rc = 1;
  }

  // ========================================================================= 
  // Test Complete
  // ========================================================================= 
  printf("\n---- TEST %s ----\n", (rc == 0) ? "PASSED" : "FAILED");

  if (bar_handle != -1) {
    fpga_pci_detach(bar_handle);
  }

  return rc;
}