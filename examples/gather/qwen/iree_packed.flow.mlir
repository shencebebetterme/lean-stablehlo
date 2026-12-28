#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>
#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1) -> (d0, d1)>
#map5 = affine_map<(d0, d1) -> ()>
#map6 = affine_map<(d0, d1) -> (d1)>
#device_target_local = #hal.device.target<"local", [#executable_target_embedded_elf_x86_64]> : !hal.device
module @jit_ordered attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #device_target_local
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_elementwise_23296_i8 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_elementwise_23296_i8(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<23296xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<23296xi8>>) {
        %c128_i16 = arith.constant 128 : i16
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [23296], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<23296xi8>> -> tensor<23296xi8>
        %1 = tensor.empty() : tensor<23296xi8>
        %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%0 : tensor<23296xi8>) outs(%1 : tensor<23296xi8>) {
        ^bb0(%in: i8, %out: i8):
          %3 = arith.extui %in : i8 to i16
          %4 = arith.subi %3, %c128_i16 : i16
          %5 = arith.trunci %4 : i16 to i8
          linalg.yield %5 : i8
        } -> tensor<23296xi8>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [23296], strides = [1] : tensor<23296xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<23296xi8>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_1 {
    flow.executable.export public @main_dispatch_1_matmul_26x9728x896_i8xi8xi32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_1_matmul_26x9728x896_i8xi8xi32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<26x896xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<9728x896xi8>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<9728xi32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x9728xi32>>) {
        %c0_i32 = arith.constant 0 : i32
        %c128_i32 = arith.constant 128 : i32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [26, 896], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<26x896xi8>> -> tensor<26x896xi8>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [9728, 896], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9728x896xi8>> -> tensor<9728x896xi8>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>> -> tensor<i8>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0], sizes = [9728], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<9728xi32>> -> tensor<9728xi32>
        %4 = tensor.empty() : tensor<26x9728xi32>
        %5 = linalg.fill ins(%c0_i32 : i32) outs(%4 : tensor<26x9728xi32>) -> tensor<26x9728xi32>
        %6 = linalg.matmul indexing_maps = [#map1, #map2, #map3] ins(%0, %1 : tensor<26x896xi8>, tensor<9728x896xi8>) outs(%5 : tensor<26x9728xi32>) -> tensor<26x9728xi32>
        %7 = linalg.generic {indexing_maps = [#map4, #map5, #map6, #map4], iterator_types = ["parallel", "parallel"]} ins(%6, %2, %3 : tensor<26x9728xi32>, tensor<i8>, tensor<9728xi32>) outs(%4 : tensor<26x9728xi32>) {
        ^bb0(%in: i32, %in_0: i8, %in_1: i32, %out: i32):
          %8 = arith.extui %in_0 : i8 to i32
          %9 = arith.subi %c128_i32, %8 : i32
          %10 = arith.muli %9, %in_1 : i32
          %11 = arith.addi %in, %10 : i32
          linalg.yield %11 : i32
        } -> tensor<26x9728xi32>
        iree_tensor_ext.dispatch.tensor.store %7, %arg4, offsets = [0, 0], sizes = [26, 9728], strides = [1, 1] : tensor<26x9728xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x9728xi32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_2 {
    flow.executable.export public @main_dispatch_2_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_2_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x9728xi32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x4864xi32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [1, 26, 4864], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x9728xi32>> -> tensor<26x4864xi32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0], sizes = [26, 4864], strides = [1, 1] : tensor<26x4864xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x4864xi32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_3 {
    flow.executable.export public @main_dispatch_3_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_3_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x9728xi32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x4864xi32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 4864], sizes = [1, 26, 4864], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x9728xi32>> -> tensor<26x4864xi32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0], sizes = [26, 4864], strides = [1, 1] : tensor<26x4864xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x4864xi32>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<1x26x896xi8> {iree.abi.encoding = tensor<1x26x896xui8>}, %input1: tensor<i8> {iree.abi.encoding = tensor<ui8>}, %input2: tensor<9728x896xi8>, %input3: tensor<9728xi32>) -> (%output0: tensor<1x26x4864xi32>, %output1: tensor<1x26x4864xi32>)"}} {
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1x26x896xui8> as tensor<1x26x896xi8>
    %1 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<ui8> as tensor<i8>
    %2 = hal.tensor.import %arg2 "input2" : !hal.buffer_view -> tensor<9728x896xi8>
    %3 = hal.tensor.import %arg3 "input3" : !hal.buffer_view -> tensor<9728xi32>
    %4 = flow.tensor.reshape %0 : tensor<1x26x896xi8> -> tensor<23296xi8>
    %5 = flow.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_23296_i8(%4) : (tensor<23296xi8>) -> tensor<23296xi8>
    %6 = flow.tensor.reshape %5 : tensor<23296xi8> -> tensor<26x896xi8>
    %7 = flow.dispatch @main_dispatch_1::@main_dispatch_1_matmul_26x9728x896_i8xi8xi32(%6, %2, %1, %3) : (tensor<26x896xi8>, tensor<9728x896xi8>, tensor<i8>, tensor<9728xi32>) -> tensor<26x9728xi32>
    %8 = flow.tensor.reshape %7 : tensor<26x9728xi32> -> tensor<1x26x9728xi32>
    %9 = flow.dispatch @main_dispatch_2::@main_dispatch_2_slow_memcpy(%8) : (tensor<1x26x9728xi32>) -> tensor<26x4864xi32>
    %10 = flow.tensor.reshape %9 : tensor<26x4864xi32> -> tensor<1x26x4864xi32>
    %11 = flow.dispatch @main_dispatch_3::@main_dispatch_3_slow_memcpy(%8) : (tensor<1x26x9728xi32>) -> tensor<26x4864xi32>
    %12 = flow.tensor.reshape %11 : tensor<26x4864xi32> -> tensor<1x26x4864xi32>
    %13 = hal.tensor.export %10 "output0" : tensor<1x26x4864xi32> -> !hal.buffer_view
    %14 = hal.tensor.export %12 "output1" : tensor<1x26x4864xi32> -> !hal.buffer_view
    util.return %13, %14 : !hal.buffer_view, !hal.buffer_view
  }
}
