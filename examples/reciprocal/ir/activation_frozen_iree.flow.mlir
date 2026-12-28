#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>
#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> ()>
#device_target_local = #hal.device.target<"local", [#executable_target_embedded_elf_x86_64]> : !hal.device
module @jit_quantize attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #device_target_local
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_elementwise_131328_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_elementwise_131328_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131328xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131328xf32>>) {
        %cst = arith.constant 0.0414243266 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [131328], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131328xf32>> -> tensor<131328xf32>
        %1 = tensor.empty() : tensor<131328xf32>
        %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%0 : tensor<131328xf32>) outs(%1 : tensor<131328xf32>) {
        ^bb0(%in: f32, %out: f32):
          %3 = arith.divf %in, %cst : f32
          linalg.yield %3 : f32
        } -> tensor<131328xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [131328], strides = [1] : tensor<131328xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131328xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_1 {
    flow.executable.export public @main_dispatch_1_elementwise_131328_f32xi8xi8 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_1_elementwise_131328_f32xi8xi8(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131328xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131328xi8>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 2.550000e+02 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [131328], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131328xf32>> -> tensor<131328xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<i8>> -> tensor<i8>
        %2 = tensor.empty() : tensor<131328xi8>
        %3 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel"]} ins(%0, %1 : tensor<131328xf32>, tensor<i8>) outs(%2 : tensor<131328xi8>) {
        ^bb0(%in: f32, %in_1: i8, %out: i8):
          %4 = arith.uitofp %in_1 : i8 to f32
          %5 = math.roundeven %in : f32
          %6 = arith.addf %5, %4 : f32
          %7 = arith.maximumf %6, %cst : f32
          %8 = arith.minimumf %7, %cst_0 : f32
          %9 = arith.fptoui %8 : f32 to i8
          linalg.yield %9 : i8
        } -> tensor<131328xi8>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [131328], strides = [1] : tensor<131328xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131328xi8>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<1x27x4864xf32>, %input1: tensor<i8> {iree.abi.encoding = tensor<ui8>}) -> (%output0: tensor<1x27x4864xf32>, %output1: tensor<1x27x4864xi8> {iree.abi.encoding = tensor<1x27x4864xui8>})"}} {
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1x27x4864xf32>
    %1 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<ui8> as tensor<i8>
    %2 = flow.tensor.reshape %0 : tensor<1x27x4864xf32> -> tensor<131328xf32>
    %3 = flow.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_131328_f32(%2) : (tensor<131328xf32>) -> tensor<131328xf32>
    %4 = flow.tensor.reshape %3 : tensor<131328xf32> -> tensor<1x27x4864xf32>
    %5 = flow.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_131328_f32xi8xi8(%3, %1) : (tensor<131328xf32>, tensor<i8>) -> tensor<131328xi8>
    %6 = flow.tensor.reshape %5 : tensor<131328xi8> -> tensor<1x27x4864xi8>
    %7 = hal.tensor.export %4 "output0" : tensor<1x27x4864xf32> -> !hal.buffer_view
    %8 = hal.tensor.export %6 "output1" : tensor<1x27x4864xui8> as tensor<1x27x4864xi8> -> !hal.buffer_view
    util.return %7, %8 : !hal.buffer_view, !hal.buffer_view
  }
}
