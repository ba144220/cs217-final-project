`include "common_base_test.svh"
`include "design_top_defines.vh"

bit test_failed = 0;

module design_top_base_big_test();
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
    // Load input vectors to GB large buffer (4 slots)
    // =================================================================
    top_write('{32'h33500000, 128'h00000000000000000000000000000000});
    top_write('{32'h33500100, 128'h00000000000000000000000000000000});
    top_write('{32'h33500200, 128'h00000000000000000000000000000000});
    top_write('{32'h33500300, 128'h00000000000000000000000000000000});
    top_write('{32'h33500400, 128'h00000000000000000000000000000000});
    top_write('{32'h33500500, 128'h00000000000000000000000000000000});
    top_write('{32'h33500600, 128'h00000000000000000000000000000000});
    top_write('{32'h33500700, 128'h00000000000000000000000000000000});
    top_write('{32'h33500800, 128'h00000000000000000000000000000000});
    top_write('{32'h33500900, 128'h00000000000000000000000000000000});
    top_write('{32'h33500A00, 128'h00000000000000000000000000000000});
    top_write('{32'h33500B00, 128'h00000000000000000000000000000000});
    top_write('{32'h33500C00, 128'h00000000000000000000000000000000});
    top_write('{32'h33500D00, 128'h00000000000000000000000000000000});
    top_write('{32'h33500E00, 128'h00000000000000000000000000000000});
    top_write('{32'h33500F00, 128'h00000000000000000000000000000000});
    top_write('{32'h33501000, 128'h00000000000000000000000000000000});
    top_write('{32'h33501100, 128'h00000000000000000000000000000000});
    top_write('{32'h33501200, 128'h00000000000000000000000000000000});
    top_write('{32'h33501300, 128'h00000000000000000000000000000000});
    top_write('{32'h33501400, 128'h00000000000000000000000000000000});
    top_write('{32'h33501500, 128'h00000000000000000000000000000000});
    top_write('{32'h33501600, 128'h00000000000000000000000000000000});
    top_write('{32'h33501700, 128'h00000000000000000000000000000000});
    top_write('{32'h33501800, 128'h00000000000000000000000000000000});
    top_write('{32'h33501900, 128'h00000000000000000000000000000000});
    top_write('{32'h33501A00, 128'h00000000000000000000000000000000});
    top_write('{32'h33501B00, 128'h00000000000000000000000000000000});
    top_write('{32'h33501C00, 128'h00000000000000000000000000000000});
    top_write('{32'h33501D00, 128'h00000000000000000000000000000000});
    top_write('{32'h33501E00, 128'h00000000000000000000000000000000});
    top_write('{32'h33501F00, 128'h00000000000000000000000000000000});
    top_write('{32'h33502000, 128'h00000000000000000000000000000000});
    top_write('{32'h33502100, 128'h00000000000000000000000000000000});
    top_write('{32'h33502200, 128'h00000000000000000000000000000000});
    top_write('{32'h33502300, 128'h00000000000000000000000000000000});
    top_write('{32'h33502400, 128'h00000000000000000000000000000000});
    top_write('{32'h33502500, 128'h00000000000000000000000000000000});
    top_write('{32'h33502600, 128'h00000000000000000000000000000000});
    top_write('{32'h33502700, 128'h00000000000000000000000000000000});
    top_write('{32'h33502800, 128'h00000000000000000000000000000000});
    top_write('{32'h33502900, 128'h00000000000000000000000000000000});
    top_write('{32'h33502A00, 128'h00000000000000000000000000000000});
    top_write('{32'h33502B00, 128'h00000000000000000000000000000000});
    top_write('{32'h33502C00, 128'h00000000000000000000000000000000});
    top_write('{32'h33502D00, 128'h00000000000000000000000000000000});
    top_write('{32'h33502E00, 128'h00000000000000000000000000000000});
    top_write('{32'h33502F00, 128'h00000000000000000000000000000000});
    top_write('{32'h33503000, 128'h00000000000000000000000000000000});
    top_write('{32'h33503100, 128'h00000000000000000000000000000000});
    top_write('{32'h33503200, 128'h00000000000000000000000000000000});
    top_write('{32'h33503300, 128'h00000000000000000000000000000000});
    top_write('{32'h33503400, 128'h00000000000000000000000000000000});
    top_write('{32'h33503500, 128'h00000000000000000000000000000000});
    top_write('{32'h33503600, 128'h00000000000000000000000000000000});
    top_write('{32'h33503700, 128'h00000000000000000000000000000000});
    top_write('{32'h33503800, 128'h00000000000000000000000000000000});
    top_write('{32'h33503900, 128'h00000000000000000000000000000000});
    top_write('{32'h33503A00, 128'h00000000000000000000000000000000});
    top_write('{32'h33503B00, 128'h00000000000000000000000000000000});
    top_write('{32'h33503C00, 128'h00000000000000000000000000000000});
    top_write('{32'h33503D00, 128'h00000000000000000000000000000000});
    top_write('{32'h33503E00, 128'h00000000000000000000000000000000});
    top_write('{32'h33503F00, 128'h00000000000000000000000000000000});


    // =================================================================
    // Load 16 weight rows to PE weight memory
    // =================================================================
    top_write('{32'h34500000, 128'hC74278675C7F32026BD421D788E1D68C});
    top_write('{32'h34500010, 128'hD0319B6C21E7A2FDA174272E5EC23966});
    top_write('{32'h34500020, 128'h5781547CB8E9DD33A331DDE2178B1B85});
    top_write('{32'h34500030, 128'h4C8C4B8304BCB9614E92D9208D22BBEB});
    top_write('{32'h34500040, 128'h67AD5414A9D9B7200DC7A487C5BFA479});
    top_write('{32'h34500050, 128'h69AB46F7D70083F70292B32C4A09CF2D});
    top_write('{32'h34500060, 128'h161F65749B261E3FD103A7F427208FCB});
    top_write('{32'h34500070, 128'hAABCB5EFB2819ED0ED6A7A4AE1356000});
    top_write('{32'h34500080, 128'hF6D7D9415D2D4CDAC59C9EC4A9695EE4});
    top_write('{32'h34500090, 128'h17899ACBF78E9E7F7F1519733E0DFD81});
    top_write('{32'h345000A0, 128'hFCFD96D169A343A4ACC647814E3AD635});
    top_write('{32'h345000B0, 128'h5C0F148DE065D4848582459D58371BA5});
    top_write('{32'h345000C0, 128'hCC77DBF7B30AE0F6A96684FC1E5515A8});
    top_write('{32'h345000D0, 128'hC5AA491813F2CD9DC97FD011DF439320});
    top_write('{32'h345000E0, 128'hB8E6F69A72129DD4520BE5B52C4EE908});
    top_write('{32'h345000F0, 128'h38B305DEDFD4E551679295D0AE2D9CD6});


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
    top_write('{32'h345000a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345000b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345000c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345000d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345000e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345000f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500100, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500110, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500120, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500130, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500140, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500150, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500160, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500170, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500180, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500190, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345001a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345001b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345001c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345001d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345001e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345001f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500200, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500210, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500220, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500230, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500240, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500250, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500260, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500270, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500280, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500290, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345002a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345002b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345002c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345002d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345002e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345002f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500300, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500310, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500320, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500330, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500340, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500350, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500360, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500370, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500380, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500390, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345003a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345003b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345003c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345003d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345003e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345003f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500400, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500410, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500420, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500430, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500440, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500450, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500460, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500470, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500480, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500490, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345004a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345004b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345004c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345004d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345004e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345004f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500500, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500510, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500520, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500530, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500540, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500550, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500560, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500570, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500580, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500590, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345005a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345005b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345005c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345005d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345005e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345005f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500600, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500610, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500620, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500630, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500640, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500650, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500660, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500670, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500680, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500690, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345006a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345006b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345006c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345006d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345006e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345006f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500700, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500710, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500720, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500730, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500740, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500750, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500760, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500770, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500780, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500790, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345007a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345007b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345007c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345007d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345007e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345007f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500800, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500810, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500820, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500830, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500840, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500850, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500860, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500870, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500880, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500890, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345008a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345008b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345008c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345008d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345008e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345008f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500900, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500910, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500920, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500930, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500940, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500950, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500960, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500970, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500980, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500990, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h345009a0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h345009b0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h345009c0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h345009d0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h345009e0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h345009f0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500A00, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500A10, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500A20, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500A30, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500A40, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500A50, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500A60, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500A70, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500A80, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500A90, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h34500Aa0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h34500Ab0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h34500Ac0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h34500Ad0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h34500Ae0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h34500Af0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500B00, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500B10, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500B20, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500B30, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500B40, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500B50, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500B60, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500B70, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500B80, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500B90, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h34500Ba0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h34500Bb0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h34500Bc0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h34500Bd0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h34500Be0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h34500Bf0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500C00, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500C10, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500C20, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500C30, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500C40, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500C50, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500C60, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500C70, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500C80, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500C90, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h34500Ca0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h34500Cb0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h34500Cc0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h34500Cd0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h34500Ce0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h34500Cf0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500D00, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500D10, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500D20, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500D30, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500D40, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500D50, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500D60, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500D70, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500D80, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500D90, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h34500Da0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h34500Db0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h34500Dc0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h34500Dd0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h34500De0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h34500Df0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500E00, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500E10, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500E20, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500E30, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500E40, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500E50, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500E60, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500E70, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500E80, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500E90, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h34500Ea0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h34500Eb0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h34500Ec0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h34500Ed0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h34500Ee0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h34500Ef0, 128'ha0e4929986ff60f09be854c4d1e27daa});
    top_write('{32'h34500F00, 128'h6c9b78c7e7fd5c7f5e74d4d766c2d6e1});
    top_write('{32'h34500F10, 128'hb9bcb8e992d9a3dd8dbbdde2e3ebd0e6});
    top_write('{32'h34500F20, 128'h83f7b7d992b3a4c7b2cfbfc567ad8c9e});
    top_write('{32'h34500F30, 128'hd0ed3fd160e1a7f41f418fcb749bd7f7});
    top_write('{32'h34500F40, 128'h3e73c4c5bffda9e4d9f6b5bc5ddab2ef});
    top_write('{32'h34500F50, 128'h589d4e81fcfd82d6a3d1cbf7acc68e9e});
    top_write('{32'h34500F60, 128'h529355a8dbf75ca0e0f6d4e0a9fc8485});
    top_write('{32'h34500F70, 128'hd6e6c5e99af649aa9dd4cdf2b5e5d0df});
    top_write('{32'h34500F80, 128'h909db3d49acadfe5b6fa92958cf4aed0});
    top_write('{32'h34500F90, 128'h7d9de0f395a798af78966c9b7af4cef6});
    top_write('{32'h34500Fa0, 128'hfcfebfd56bf37da4e7e7a7e446a7c9ff});
    top_write('{32'h34500Fb0, 128'hd8ea879898dad0dad3e5d9f469ffadd5});
    top_write('{32'h34500Fc0, 128'he4f490912b98a1e7b9e0a1c1d9ef527b});
    top_write('{32'h34500Fd0, 128'h4bae9fc6a6afa5d188dc6692a2b268f0});
    top_write('{32'h34500Fe0, 128'h1626222d6b7d6b926f9769d4ebfdcae9});
    top_write('{32'h34500Ff0, 128'ha0e4929986ff60f09be854c4d1e27daa});

    // =================================================================
    // Phase 1: sparse_n = 4 (1 output vector)
    // =================================================================
    $display("\n--- Phase 1: sparse_n=4 ---");
    top_write('{32'h33400010, 128'h40000100000001});          // GBCore config 
    top_write('{32'h34400010, 128'h4010100000001});            // PEConfig: sparse_n=4
    top_write('{32'h34400020, 128'h1000});                      // PEManager: num_input=1
    top_write('{32'h34800010, 128'h102000001});                // ActUnit config: num_output=1
    top_write('{32'h34800020, 128'h4030});                     // ActUnit instructions: INPE, OUTGB
    top_write('{32'h33700010, 128'h4000100010110010000000001});// GBControl config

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
    top_read('{32'h33500400, '0, 128'h00000000000000000000000000000000});

    // =================================================================
    // Phase 2: sparse_n = 2 (2 output vectors)
    // =================================================================
    $display("\n--- Phase 2: sparse_n=2 ---");
    
    top_write('{32'h34400010, 128'h2010100000001});            // PEConfig: sparse_n=2  
    top_write('{32'h34800010, 128'h202000001});                // ActUnit config: num_output=2
    top_write('{32'h33700010, 128'h2000100010110010000000001});// GBControl config
     
    top_write('{32'h33000010, 128'h0});                        // Start GBControl
    repeat(20) top_write('{32'h34500F00, 128'hDEADBEEFDEADBEEFDEADBEEFDEADBEEF});

    ocl_rd32(ADDR_TOP_COMPUTE, compute_cycles); 
    $display("Phase 2 compute cycles = %0d", compute_cycles);

    $display("\n--- Verifying Phase 2 (2 outputs) ---");
    top_read('{32'h33500400, '0, 128'h00000000000000000000000000000000});
    top_read('{32'h33500500, '0, 128'h00000000000000000000000000000000});

    // =================================================================
    // Phase 3: sparse_n = 1 (4 output vectors)
    // =================================================================
    $display("\n--- Phase 3: sparse_n=1 ---");
    top_write('{32'h34400010, 128'h1010100000001});            // PEConfig: sparse_n=1
    top_write('{32'h34800010, 128'h402000001});                // ActUnit config: num_output=4
    top_write('{32'h33700010, 128'h1000100010110010000000001});// GBControl config



    top_write('{32'h33000010, 128'h0});                        // Start GBControl
    repeat(150) top_write('{32'h33500FF0, 128'hDEADBEEFDEADBEEFDEADBEEFDEADBEEF});

    ocl_rd32(ADDR_TOP_COMPUTE, compute_cycles); 
    $display("Phase 3 compute cycles = %0d", compute_cycles);

    $display("\n--- Verifying Phase 3 (4 outputs) ---");
    top_read('{32'h33500400, '0, 128'h00000000000000000000000000000000});
    top_read('{32'h33500500, '0, 128'h00000000000000000000000000000000});
    top_read('{32'h33500600, '0, 128'h00000000000000000000000000000000});
    top_read('{32'h33500700, '0, 128'h00000000000000000000000000000000});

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
