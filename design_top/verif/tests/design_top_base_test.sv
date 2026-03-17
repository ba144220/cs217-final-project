`include "common_base_test.svh"
`include "design_top_defines.vh"

bit test_failed = 0;

module design_top_base_test();
import tb_type_defines_pkg::*;

  typedef struct {
    logic [31:0] addr;
    logic [127:0] data;
  } AxiWriteCommand;

  typedef struct {
    logic [31:0] addr;
    logic [127:0] data;
    logic [127:0] expected_read_data;
  } AxiReadCommand;


  task automatic ocl_wr32(input logic [ADDR_WIDTH_OCL - 1 : 0] addr, input logic [WIDTH_AXI - 1:0] data);
    tb.poke_ocl(.addr(addr), .data(data));
  endtask

  task automatic ocl_rd32(input logic [ADDR_WIDTH_OCL - 1 : 0] addr, output logic [WIDTH_AXI - 1:0] data);
    tb.peek_ocl(.addr(addr), .data(data));
  endtask

  task automatic top_write(input AxiWriteCommand write_command);
    // Write address to AW channel
    // Strobe = 1ffff
    logic [49:0] transfer_addr = {8'b0, write_command.addr, 10'b0};
    logic [144:0] transfer_data = {17'h1ffff, write_command.data};

    for (int i = 0; i < LOOP_TOP_AXI_AW; i++) begin
        logic [31:0] temp_addr;
        temp_addr = transfer_addr[i*32 +: 32];
        if (i == LOOP_TOP_AXI_AW - 1) begin
          temp_addr = {14'b0, transfer_addr[49:32]};
        end
        ocl_wr32(ADDR_TOP_AXI_AW_START + i*4, temp_addr);
        #10ns;
    end

    #100ns;
        
   // Write data to W channel
    for (int i = 0; i < LOOP_TOP_AXI_W; i++) begin
        logic [31:0] temp_data;
        temp_data = transfer_data[i*32 +: 32];
        if (i == LOOP_TOP_AXI_W - 1) begin
          temp_data = {17'd0, transfer_data[144:128]};
        end
        ocl_wr32(ADDR_TOP_AXI_W_START + i*4, temp_data);
        #10ns;
    end
  endtask

  task automatic top_read(AxiReadCommand read_command);
    logic [49:0] transfer_addr = {8'b0, read_command.addr, 10'b0};
    logic [159:0] transfer_data;

    // Write address to AR channel
    for (int i = 0; i < LOOP_TOP_AXI_AR; i++) begin
        logic [31:0] temp_addr;
        temp_addr = transfer_addr[i*32 +: 32];
        if (i == LOOP_TOP_AXI_AR - 1) begin
          temp_addr = {18'd0, transfer_addr[49:32]};
        end
        ocl_wr32(ADDR_TOP_AXI_AR_START + i*4, temp_addr);
        #10ns;
    end

    #100ns;

    // Read data from R channel
    for (int i = 0; i < LOOP_TOP_AXI_R; i++) begin
        logic [31:0] temp_data;
        ocl_rd32(ADDR_TOP_AXI_R_START + i*4, temp_data);
        #10ns;
        transfer_data[i*32 +: 32] = temp_data;
    end
    read_command.data = transfer_data[137:10];

    if (read_command.data != read_command.expected_read_data) begin
      $error(" Read data vs expected data mismatch! Read data = 0x%h, Expected data = 0x%h", read_command.data, read_command.expected_read_data);
      test_failed = 1'b1;
    end
    else begin
      $display("Read value matches the expected = 0x%h at 0x%h", read_command.data, read_command.addr);
    end
    

  endtask

  // =========================================================================
  // Main Test Sequence — 2:4 Sparse Test
  // Runs 3 phases: sparse_n=4, sparse_n=2, sparse_n=1
  // =========================================================================
  initial begin
    logic [31:0] interrupt_cycles;
    logic [31:0] compute_cycles;

    tb.power_up(.clk_recipe_a(ClockRecipe::A0),
                .clk_recipe_b(ClockRecipe::B0),
                .clk_recipe_c(ClockRecipe::C0));

    #500ns;
    $display("\n Starting Sparse Test...\n");

    // =================================================================
    // Load input vectors to GB large buffer (1 slot)
    // =================================================================
    top_write('{32'h33500000, 128'h373f45466d714ee483f8fe0b64a9566e});

    // =================================================================
    // Load 16 weight rows to PE weight memory
    // =================================================================
    top_write('{32'h34500000, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500010, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500020, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500030, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500040, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500050, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500060, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500070, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500080, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500090, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345000A0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345000B0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345000C0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345000D0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345000E0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345000F0, 128'ha0e4929986ff60f09be854c4d1e27daa});

    // =================================================================
    // Load indices to index memory
    // =================================================================
    top_write('{32'h34700000, 128'h67de3876});
    top_write('{32'h34700010, 128'h14478eb1});
    top_write('{32'h34700020, 128'h96e62be7});
    top_write('{32'h34700030, 128'he92e2e91});
    top_write('{32'h34700040, 128'h132c71cb});
    top_write('{32'h34700050, 128'hb647244e});
    top_write('{32'h34700060, 128'h284b42ce});
    top_write('{32'h34700070, 128'hc3bbebb8});
    top_write('{32'h34700080, 128'h37b8b43b});
    top_write('{32'h34700090, 128'h32c62b77});
    top_write('{32'h347000a0, 128'h7cc999b4});
    top_write('{32'h347000b0, 128'h986c82bb});
    top_write('{32'h347000c0, 128'h177bcdc4});
    top_write('{32'h347000d0, 128'h647b7cc3});
    top_write('{32'h347000e0, 128'h3938b113});
    top_write('{32'h347000f0, 128'h4d17138d});

    // =================================================================
    // Phase 1: sparse_n = 4 (1 output vector)
    // =================================================================
    $display("\n--- Phase 1: sparse_n=4 ---");
    top_write('{32'h33400010, 128'h40000100000001});          // GBCore config 
    top_write('{32'h34400010, 128'h4010100000001});           // PEConfig: sparse_n=4
    top_write('{32'h34400020, 128'h100});                     // PEManager: num_input=1
    top_write('{32'h34800010, 128'h102000001});               // ActUnit config: num_output=1
    top_write('{32'h34800020, 128'h4030});                    // ActUnit instructions: INPE, OUTGB
    top_write('{32'h33700010, 128'h4000100010101010000000001});// GBControl config
    
    // read all configs
    //top_read('{32'h33400010, '0, 128'h40000100000001});          // GBCore config 
    //top_read('{32'h34400020, '0, 128'h100});                      // PEManager: num_input=1
    //top_read('{32'h34800020, '0, 128'h4030});                     // ActUnit instructions: INPE, OUTGB
    //top_read('{32'h34400010, '0, 128'h4010100000001});            // PEConfig: sparse_n=4
    //top_read('{32'h34800010, '0, 128'h102000001});                // ActUnit config: num_output=1
    //top_read('{32'h33700010, '0, 128'h4000100010101010000000001});// GBControl config
    
    top_write('{32'h33000010, 128'h0});                        // Start GBControl
    repeat(20) top_write('{32'h34500F00, 128'hDEADBEEFDEADBEEFDEADBEEFDEADBEEF});
    
    ocl_rd32(ADDR_TOP_COMPUTE, compute_cycles); 
    $display("Phase 1 compute cycles = %0d", compute_cycles);

    $display("\n--- Verifying Phase 1 (1 output) ---");
    top_read('{32'h33500400, '0, 128'h615c5459767f5f757e69677f60657953});

    // =================================================================
    // Phase 2: sparse_n = 2 (2 output vectors)
    // =================================================================
    $display("\n--- Phase 2: sparse_n=2 ---");
    
    top_write('{32'h34400010, 128'h2010100000001});            // PEConfig: sparse_n=2  
    top_write('{32'h34800010, 128'h202000001});                // ActUnit config: num_output=2
    top_write('{32'h33700010, 128'h2000100010101010000000001});// GBControl config
    top_write('{32'h33000010, 128'h0});                        // Start GBControl
    repeat(20) top_write('{32'h34500F00, 128'hDEADBEEFDEADBEEFDEADBEEFDEADBEEF});

    ocl_rd32(ADDR_TOP_COMPUTE, compute_cycles); 
    $display("Phase 2 compute cycles = %0d", compute_cycles);

    $display("\n--- Verifying Phase 2 (2 outputs) ---");
    top_read('{32'h33500400, '0, 128'h22302530413f303d3e2c2d3f39343e31});
    top_read('{32'h33500500, '0, 128'h3f2c2f29344d2e383f3d3a4127313b22});

    // =================================================================
    // Phase 3: sparse_n = 1 (4 output vectors)
    // =================================================================
    $display("\n--- Phase 3: sparse_n=1 ---");
    top_write('{32'h34400010, 128'h1010100000001});            // PEConfig: sparse_n=1
    top_write('{32'h34800010, 128'h402000001});                // ActUnit config: num_output=4
    top_write('{32'h33700010, 128'h1000100010101010000000001});// GBControl config
    top_write('{32'h33000010, 128'h0});                        // Start GBControl
    repeat(150) top_write('{32'h33500FF0, 128'hDEADBEEFDEADBEEFDEADBEEFDEADBEEF});

    ocl_rd32(ADDR_TOP_COMPUTE, compute_cycles); 
    $display("Phase 3 compute cycles = %0d", compute_cycles);

    $display("\n--- Verifying Phase 3 (4 outputs) ---");
    top_read('{32'h33500400, '0, 128'h1924141e2d24191b1c22132b24192515});
    top_read('{32'h33500500, '0, 128'h090c1112141b1721220a1a14151b191c});
    top_read('{32'h33500600, '0, 128'h26121914162e231c261f2d1e16261c14});
    top_read('{32'h33500700, '0, 128'h373f45466d714ee483f8fe0b64a9566e});

    // =================================================================
    // Read performance counters
    // =================================================================
    ocl_rd32(ADDR_TOP_INTERRUPT, interrupt_cycles);
    $display("\nInterrupt cycles       = %0d", interrupt_cycles);
    if (interrupt_cycles <= 10) begin
      $error(" Interrupt cycles lesser than expected! Interrupt cycles = %0d", interrupt_cycles);
      test_failed = 1'b1;
    end

    #500ns;
    tb.power_down();

    if (!test_failed)
      $display("---- TEST PASSED ----");
    else
      $display("---- TEST FAILED ----");

    $finish;
  end
endmodule
