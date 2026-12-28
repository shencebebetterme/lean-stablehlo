#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>
#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map4 = affine_map<(d0, d1) -> ()>
#map5 = affine_map<(d0, d1) -> (d1)>
#device_target_local = #hal.device.target<"local", [#executable_target_embedded_elf_x86_64]> : !hal.device
module @jit_ordered attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #device_target_local
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_reduction_26x896x448_i32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_reduction_26x896x448_i32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<896x896xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x896xi8>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<896xi32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x896xi32>>) {
        %c0_i32 = arith.constant 0 : i32
        %c-32768_i32 = arith.constant -32768 : i32
        %c32767_i32 = arith.constant 32767 : i32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>> -> tensor<i8>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0], sizes = [896], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<896xi32>> -> tensor<896xi32>
        %2 = tensor.empty() : tensor<26x896xi32>
        %3 = tensor.empty() : tensor<896x448xi32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1], sizes = [896, 448], strides = [1, 2] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<896x896xi8>> -> tensor<896x448xi8>
        %5 = tensor.empty() : tensor<26x448xi32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 1], sizes = [1, 26, 448], strides = [1, 1, 2] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x896xi8>> -> tensor<26x448xi8>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [896, 448], strides = [1, 2] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<896x896xi8>> -> tensor<896x448xi8>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0], sizes = [1, 26, 448], strides = [1, 1, 2] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x26x896xi8>> -> tensor<26x448xi8>
        %9 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<26x448xi8>) outs(%5 : tensor<26x448xi32>) {
        ^bb0(%in: i8, %out: i32):
          %16 = arith.extui %in : i8 to i32
          linalg.yield %16 : i32
        } -> tensor<26x448xi32>
        %10 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<26x448xi8>) outs(%5 : tensor<26x448xi32>) {
        ^bb0(%in: i8, %out: i32):
          %16 = arith.extui %in : i8 to i32
          linalg.yield %16 : i32
        } -> tensor<26x448xi32>
        %11 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<26x896xi32>) -> tensor<26x896xi32>
        %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<896x448xi8>) outs(%3 : tensor<896x448xi32>) {
        ^bb0(%in: i8, %out: i32):
          %16 = arith.extsi %in : i8 to i32
          linalg.yield %16 : i32
        } -> tensor<896x448xi32>
        %13 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<896x448xi8>) outs(%3 : tensor<896x448xi32>) {
        ^bb0(%in: i8, %out: i32):
          %16 = arith.extsi %in : i8 to i32
          linalg.yield %16 : i32
        } -> tensor<896x448xi32>
        %14 = linalg.generic {indexing_maps = [#map1, #map2, #map1, #map2, #map3], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %13, %9, %12 : tensor<26x448xi32>, tensor<896x448xi32>, tensor<26x448xi32>, tensor<896x448xi32>) outs(%11 : tensor<26x896xi32>) {
        ^bb0(%in: i32, %in_0: i32, %in_1: i32, %in_2: i32, %out: i32):
          %16 = arith.muli %in_1, %in_2 : i32
          %17 = arith.muli %in, %in_0 : i32
          %18 = arith.addi %17, %16 : i32
          %19 = arith.maxsi %18, %c-32768_i32 : i32
          %20 = arith.minsi %19, %c32767_i32 : i32
          %21 = arith.trunci %20 : i32 to i16
          %22 = arith.extsi %21 : i16 to i32
          %23 = arith.addi %out, %22 : i32
          linalg.yield %23 : i32
        } -> tensor<26x896xi32>
        %15 = linalg.generic {indexing_maps = [#map, #map4, #map5, #map], iterator_types = ["parallel", "parallel"]} ins(%14, %0, %1 : tensor<26x896xi32>, tensor<i8>, tensor<896xi32>) outs(%2 : tensor<26x896xi32>) {
        ^bb0(%in: i32, %in_0: i8, %in_1: i32, %out: i32):
          %16 = arith.extui %in_0 : i8 to i32
          %17 = arith.muli %16, %in_1 : i32
          %18 = arith.subi %in, %17 : i32
          linalg.yield %18 : i32
        } -> tensor<26x896xi32>
        iree_tensor_ext.dispatch.tensor.store %15, %arg4, offsets = [0, 0], sizes = [26, 896], strides = [1, 1] : tensor<26x896xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<26x896xi32>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<1x26x896xi8> {iree.abi.encoding = tensor<1x26x896xui8>}, %input1: tensor<i8> {iree.abi.encoding = tensor<ui8>}, %input2: tensor<896x896xi8>, %input3: tensor<896xi32>) -> (%output0: tensor<1x26x896xi32>)"}} {
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1x26x896xui8> as tensor<1x26x896xi8>
    %1 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<ui8> as tensor<i8>
    %2 = hal.tensor.import %arg2 "input2" : !hal.buffer_view -> tensor<896x896xi8>
    %3 = hal.tensor.import %arg3 "input3" : !hal.buffer_view -> tensor<896xi32>
    %4 = flow.dispatch @main_dispatch_0::@main_dispatch_0_reduction_26x896x448_i32(%2, %0, %1, %3) : (tensor<896x896xi8>, tensor<1x26x896xi8>, tensor<i8>, tensor<896xi32>) -> tensor<26x896xi32>
    %5 = flow.tensor.reshape %4 : tensor<26x896xi32> -> tensor<1x26x896xi32>
    %6 = hal.tensor.export %5 "output0" : tensor<1x26x896xi32> -> !hal.buffer_view
    util.return %6 : !hal.buffer_view
  }
}
