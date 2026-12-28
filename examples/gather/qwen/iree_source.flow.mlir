#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>
#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<() -> ()>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> (d0)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map5 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map6 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map7 = affine_map<(d0, d1) -> ()>
#map8 = affine_map<(d0, d1) -> (d1)>
#device_target_local = #hal.device.target<"local", [#executable_target_embedded_elf_x86_64]> : !hal.device
module @jit_ordered attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #device_target_local
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_elementwise_broadcast_23296_i8 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_elementwise_broadcast_23296_i8(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<896xi32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<26x896xi8>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<23296xi8>>) {
        %c896 = arith.constant 896 : index
        %c895 = arith.constant 895 : index
        %c128_i16 = arith.constant 128 : i16
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [896], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<896xi32>> -> tensor<896xi32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [26, 896], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<26x896xi8>> -> tensor<26x896xi8>
        %2 = tensor.empty() : tensor<23296xi8>
        %3 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%2 : tensor<23296xi8>) {
        ^bb0(%out: i8):
          %4 = linalg.index 0 : index
          %5 = arith.remsi %4, %c896 : index
          %6 = arith.divsi %4, %c896 : index
          %extracted = tensor.extract %0[%5] : tensor<896xi32>
          %7 = arith.index_castui %extracted : i32 to index
          %8 = arith.minui %7, %c895 : index
          %extracted_0 = tensor.extract %1[%6, %8] : tensor<26x896xi8>
          %9 = arith.extui %extracted_0 : i8 to i16
          %10 = arith.subi %9, %c128_i16 : i16
          %11 = arith.trunci %10 : i16 to i8
          linalg.yield %11 : i8
        } -> tensor<23296xi8>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [23296], strides = [1] : tensor<23296xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<23296xi8>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_1 {
    flow.executable.export public @main_dispatch_1_elementwise workgroups() -> (index, index, index) {
      %c1 = arith.constant 1 : index
      flow.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_1_elementwise(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<i32>>) {
        %c128_i32 = arith.constant 128 : i32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>> -> tensor<i8>
        %1 = tensor.empty() : tensor<i32>
        %2 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = []} ins(%0 : tensor<i8>) outs(%1 : tensor<i32>) {
        ^bb0(%in: i8, %out: i32):
          %3 = arith.extui %in : i8 to i32
          %4 = arith.subi %c128_i32, %3 : i32
          linalg.yield %4 : i32
        } -> tensor<i32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [], sizes = [], strides = [] : tensor<i32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<i32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_2 {
    flow.executable.export public @main_dispatch_2_reduction_4864x896_i8xi32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_2_reduction_4864x896_i8xi32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4864x896xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4864xi32>>) {
        %c0_i32 = arith.constant 0 : i32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4864, 896], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4864x896xi8>> -> tensor<4864x896xi8>
        %1 = tensor.empty() : tensor<4864xi32>
        %2 = linalg.fill ins(%c0_i32 : i32) outs(%1 : tensor<4864xi32>) -> tensor<4864xi32>
        %3 = linalg.generic {indexing_maps = [#map2, #map3], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<4864x896xi8>) outs(%2 : tensor<4864xi32>) {
        ^bb0(%in: i8, %out: i32):
          %4 = arith.extsi %in : i8 to i32
          %5 = arith.addi %out, %4 : i32
          linalg.yield %5 : i32
        } -> tensor<4864xi32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg1, offsets = [0], sizes = [4864], strides = [1] : tensor<4864xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4864xi32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_3 {
    flow.executable.export public @main_dispatch_3_matmul_26x4864x896_i8xi8xi32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_3_matmul_26x4864x896_i8xi8xi32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<26x896xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4864x896xi8>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<i32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4864xi32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x4864xi32>>) {
        %c0_i32 = arith.constant 0 : i32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [26, 896], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<26x896xi8>> -> tensor<26x896xi8>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [4864, 896], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4864x896xi8>> -> tensor<4864x896xi8>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i32>> -> tensor<i32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0], sizes = [4864], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4864xi32>> -> tensor<4864xi32>
        %4 = tensor.empty() : tensor<26x4864xi32>
        %5 = linalg.fill ins(%c0_i32 : i32) outs(%4 : tensor<26x4864xi32>) -> tensor<26x4864xi32>
        %6 = linalg.matmul indexing_maps = [#map4, #map5, #map6] ins(%0, %1 : tensor<26x896xi8>, tensor<4864x896xi8>) outs(%5 : tensor<26x4864xi32>) -> tensor<26x4864xi32>
        %7 = linalg.generic {indexing_maps = [#map2, #map7, #map8, #map2], iterator_types = ["parallel", "parallel"]} ins(%6, %2, %3 : tensor<26x4864xi32>, tensor<i32>, tensor<4864xi32>) outs(%4 : tensor<26x4864xi32>) {
        ^bb0(%in: i32, %in_0: i32, %in_1: i32, %out: i32):
          %8 = arith.muli %in_0, %in_1 : i32
          %9 = arith.addi %in, %8 : i32
          linalg.yield %9 : i32
        } -> tensor<26x4864xi32>
        iree_tensor_ext.dispatch.tensor.store %7, %arg4, offsets = [0, 0], sizes = [26, 4864], strides = [1, 1] : tensor<26x4864xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x4864xi32>>
        return
      }
    }
  }
  util.global private @__constant_tensor_896xi32 <inlining_policy = #util.inline.never> {stream.affinity.default = #hal.device.affinity<@__device_0>} = dense<"0x0000000073000000020000000B0000000400000001000000060000000900000008000000070000000A000000050000000C000000410000000E0000003F000000100000000D00000012000000330000001400000049000000160000000300000018000000130000001A0000001B0000001C0000001D0000001E0000001F000000200000002100000022000000230000002400000019000000260000002700000028000000290000002A000000110000002C0000002D0000002E0000000F000000300000001700000032000000150000003400000025000000360000002F00000038000000B10000003A0000004B0000003C0000003D0000003E0000004500000040000000310000004200000039000000440000003B0000004600000047000000480000002B0000004A000000430000004C0000004F0000004E0000004D0000005000000055000000520000008F000000540000006B000000560000005700000058000000370000005A0000005D0000005C000000510000005E000000670000006000000061000000620000006300000064000000650000006600000077000000680000006F0000006A0000007B0000006C0000006D0000006E00000059000000700000007100000072000000890000007400000075000000760000005F000000780000005B0000007A000000690000007C0000008D0000007E0000007F0000008000000081000000820000008300000084000000850000008600000087000000880000009B0000008A000000350000008C000000930000008E0000007D0000009000000097000000920000008B000000940000009500000096000000BF00000098000000910000009A000000790000009C000000D50000009E0000009F000000A0000000A1000000A200000099000000A4000000B5000000A6000000A7000000A8000000AD000000AA000000AB000000AC0000009D000000AE000000A3000000B000000053000000B2000000B3000000B4000000A5000000B6000000CB000000B8000000C3000000BA000000AF000000BC000000B7000000BE000000DB000000C0000000B9000000C2000000D9000000C400000005010000C6000000BD000000C8000000CD000000CA000000BB000000CC000000C5000000CE000000CB010000D0000000C9000000D2000000C7000000D4000000CF000000D60000004B010000D8000000D3000000DA000000E5000000DC000000D7000000DE000000DF000000E0000000E9000000E20000000D010000E4000000D1000000E6000000E7000000E8000000EF000000EA000000EB000000EC000000ED000000EE000000E3000000F0000000F1000000F2000000F3000000F4000000F5000000F60000001F010000F8000000F9000000FA00000015010000FC000000FD000000FE000000FF0000000001000001010000020100000301000004010000E1000000060100001B01000008010000090100000A0100000B0100000C010000290100000E0100000F010000100100001101000012010000DD0000001401000037010000160100001701000018010000070100001A010000130100001C010000FB0000001E010000C1000000200100002101000022010000F70000002401000025010000260100002D01000028010000570100002A010000350100002C010000310100002E0100002F010000300100001901000032010000270100003401000043010000360100004F01000038010000390100003A0100003B0100003C0100003D0100003E01000055010000400100003301000042010000410100004401000069010000460100004701000048010000490100004A0100005F0100004C0100004D0100004E0100002B01000050010000510100005201000053010000540100005B010000560100004501000058010000770100005A010000810100005C0100005D0100005E01000059010000600100003F010000620100006301000064010000650100006601000067010000680100006F0100006A0100006B0100006C0100006D0100006E01000061010000700100007301000072010000710100007401000075010000760100008501000078010000890100007A0100007B0100007C0100007D0100007E0100007F010000800100008301000082010000790100008401000091010000860100009B01000088010000A30100008A010000230100008C0100008B0100008E0100008F0100009001000087010000920100008D010000940100009301000096010000C101000098010000970100009A010000A50100009C010000AD0100009E010000C7010000A0010000DB010000A2010000AF010000A4010000BD010000A6010000A7010000A8010000A9010000AA0100009F010000AC010000B1010000AE010000C9010000B0010000A1010000B2010000C5010000B4010000B5010000B6010000BF010000B8010000B9010000BA010000BB010000BC0100001D010000BE01000099010000C0010000AB010000C2010000CD010000C4010000E7010000C6010000D3010000C8010000DD010000CA010000CF010000CC0100009D010000CE01000095010000D0010000D7010000D2010000E1010000D4010000D5010000D6010000D9010000D8010000D1010000DA010000C3010000DC010000F1010000DE010000B7010000E00100000B020000E2010000DF010000E401000001020000E6010000B3010000E8010000FD010000EA010000EB010000EC010000ED010000EE01000005020000F0010000FB010000F2010000F3010000F4010000F5010000F6010000EF010000F8010000F9010000FA01000009020000FC010000F7010000FE0100000D02000000020000E9010000020200000302000004020000E5010000060200002502000008020000070200000A020000E30100000C020000370200000E0200002902000010020000FF01000012020000230200001402000015020000160200001702000018020000190200001A0200001B0200001C0200002B0200001E0200001F02000020020000790200002202000027020000240200003B0200002602000011020000280200002D0200002A0200000F0200002C0200001D0200002E020000390200003002000031020000320200003F0200003402000021020000360200003D02000038020000330200003A020000550200003C020000450200003E02000069020000400200004D020000420200003502000044020000470200004602000041020000480200002F0200004A0200006D0200004C0200004B0200004E0200004F02000050020000750200005202000053020000540200005B020000560200005102000058020000590200005A0200007D0200005C020000890200005E0200004302000060020000610200006202000013020000640200005F0200006602000071020000680200007F0200006A020000490200006C020000810200006E0200006B0200007002000099020000720200005D0200007402000057020000760200007702000078020000730200007A0200006F0200007C020000630200007E02000067020000800200007B020000820200008302000084020000850200008602000091020000880200008D0200008A020000AD0200008C0200008F0200008E0200009B020000900200008B020000920200009302000094020000950200009602000097020000980200009D0200009A020000B10200009C0200009F0200009E020000A7020000A0020000A3020000A2020000A9020000A4020000C3020000A6020000AF020000A8020000A5020000AA020000C1020000AC020000AB020000AE02000065020000B0020000B3020000B2020000B9020000B402000087020000B6020000D3020000B8020000BF020000BA020000B5020000BC020000BD020000BE020000C7020000C0020000A1020000C2020000DF020000C4020000BB020000C6020000C9020000C8020000D5020000CA020000C5020000CC020000CF020000CE020000CB020000D0020000D1020000D2020000E7020000D4020000B7020000D6020000D7020000D8020000DD020000DA020000DB020000DC020000CD020000DE020000E5020000E0020000E1020000E2020000EB020000E4020000F3020000E6020000D9020000E8020000E9020000EA02000005030000EC020000ED020000EE020000F5020000F002000001030000F2020000E3020000F402000009030000F6020000FF020000F8020000F1020000FA020000F7020000FC020000FD020000FE020000F902000000030000FB020000020300000303000004030000EF0200000603000013030000080300000B0300000A0300001B0300000C030000150300000E0300000F030000100300002B030000120300003903000014030000070300001603000023030000180300001F0300001A0300000D0300001C0300001D0300001E03000057030000200300005F0300002203000035030000240300005D030000260300002703000028030000250300002A030000290300002C0300002F0300002E03000051030000300300003D0300003203000033030000340300002D030000360300003703000038030000170300003A0300003B0300003C030000450300003E030000310300004003000011030000420300004D030000440300003F030000460300001903000048030000430300004A030000410300004C030000470300004E0300005303000050030000710300005203000055030000540300004F030000560300006903000058030000630300005A0300005B0300005C030000210300005E0300007B030000600300007D030000620300007303000064030000670300006603000079030000680300007F0300006A030000590300006C0300006D0300006E030000610300007003000065030000720300006B0300007403000075030000760300004B03000078030000490300007A030000770300007C030000A90000007E0300006F030000"> : tensor<896xi32>
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<1x26x896xi8> {iree.abi.encoding = tensor<1x26x896xui8>}, %input1: tensor<i8> {iree.abi.encoding = tensor<ui8>}, %input2: tensor<4864x896xi8>, %input3: tensor<4864x896xi8>) -> (%output0: tensor<1x26x4864xi32>, %output1: tensor<1x26x4864xi32>)"}} {
    %__constant_tensor_896xi32 = util.global.load immutable @__constant_tensor_896xi32 : tensor<896xi32>
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1x26x896xui8> as tensor<1x26x896xi8>
    %1 = flow.tensor.reshape %0 : tensor<1x26x896xi8> -> tensor<26x896xi8>
    %2 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<ui8> as tensor<i8>
    %3 = hal.tensor.import %arg2 "input2" : !hal.buffer_view -> tensor<4864x896xi8>
    %4 = hal.tensor.import %arg3 "input3" : !hal.buffer_view -> tensor<4864x896xi8>
    %5 = flow.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_broadcast_23296_i8(%__constant_tensor_896xi32, %1) : (tensor<896xi32>, tensor<26x896xi8>) -> tensor<23296xi8>
    %6 = flow.tensor.reshape %5 : tensor<23296xi8> -> tensor<26x896xi8>
    %7 = flow.dispatch @main_dispatch_1::@main_dispatch_1_elementwise(%2) : (tensor<i8>) -> tensor<i32>
    %8 = flow.dispatch @main_dispatch_2::@main_dispatch_2_reduction_4864x896_i8xi32(%3) : (tensor<4864x896xi8>) -> tensor<4864xi32>
    %9 = flow.dispatch @main_dispatch_3::@main_dispatch_3_matmul_26x4864x896_i8xi8xi32(%6, %3, %7, %8) : (tensor<26x896xi8>, tensor<4864x896xi8>, tensor<i32>, tensor<4864xi32>) -> tensor<26x4864xi32>
    %10 = flow.tensor.reshape %9 : tensor<26x4864xi32> -> tensor<1x26x4864xi32>
    %11 = flow.dispatch @main_dispatch_2::@main_dispatch_2_reduction_4864x896_i8xi32(%4) : (tensor<4864x896xi8>) -> tensor<4864xi32>
    %12 = flow.dispatch @main_dispatch_3::@main_dispatch_3_matmul_26x4864x896_i8xi8xi32(%6, %4, %7, %11) : (tensor<26x896xi8>, tensor<4864x896xi8>, tensor<i32>, tensor<4864xi32>) -> tensor<26x4864xi32>
    %13 = flow.tensor.reshape %12 : tensor<26x4864xi32> -> tensor<1x26x4864xi32>
    %14 = hal.tensor.export %10 "output0" : tensor<1x26x4864xi32> -> !hal.buffer_view
    %15 = hal.tensor.export %13 "output1" : tensor<1x26x4864xi32> -> !hal.buffer_view
    util.return %14, %15 : !hal.buffer_view, !hal.buffer_view
  }
}
