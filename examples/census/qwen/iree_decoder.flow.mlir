#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>
#map = affine_map<(d0, d1) -> (d1, d0)>
#map1 = affine_map<(d0, d1) -> (d0)>
#device_target_local = #hal.device.target<"local", [#executable_target_embedded_elf_x86_64]> : !hal.device
module @jit_decode attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #device_target_local
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_reduction_896x2_i32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_reduction_896x2_i32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x4x896xi32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<896xi32>>) {
        %c0_i32 = arith.constant 0 : i32
        %c255_i32 = arith.constant 255 : i32
        %c2_i32 = arith.constant 2 : i32
        %c510_i32 = arith.constant 510 : i32
        %0 = tensor.empty() : tensor<896xi32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0], sizes = [1, 2, 896], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x4x896xi32>> -> tensor<2x896xi32>
        %2 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<896xi32>) -> tensor<896xi32>
        %3 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "reduction"]} ins(%1 : tensor<2x896xi32>) outs(%2 : tensor<896xi32>) {
        ^bb0(%in: i32, %out: i32):
          %4 = arith.remsi %in, %c255_i32 : i32
          %5 = arith.muli %4, %c2_i32 : i32
          %6 = arith.subi %c510_i32, %5 : i32
          %7 = arith.remsi %6, %c255_i32 : i32
          %8 = arith.addi %out, %7 : i32
          linalg.yield %8 : i32
        } -> tensor<896xi32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg1, offsets = [0], sizes = [896], strides = [1] : tensor<896xi32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<896xi32>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<1x4x896xi32>) -> (%output0: tensor<1x896xi32>)"}} {
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1x4x896xi32>
    %1 = flow.dispatch @main_dispatch_0::@main_dispatch_0_reduction_896x2_i32(%0) : (tensor<1x4x896xi32>) -> tensor<896xi32>
    %2 = flow.tensor.reshape %1 : tensor<896xi32> -> tensor<1x896xi32>
    %3 = hal.tensor.export %2 "output0" : tensor<1x896xi32> -> !hal.buffer_view
    util.return %3 : !hal.buffer_view
  }
}
