#executable_target_embedded_elf_x86_64 = #hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>
#map = affine_map<(d0) -> (d0)>
#device_target_local = #hal.device.target<"local", [#executable_target_embedded_elf_x86_64]> : !hal.device
module @jit_program attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #device_target_local
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_elementwise_65280_i64 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_elementwise_65280_i64(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<65280xi64>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<65280xi64>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65280xi64>>) {
        %c0_i64 = arith.constant 0 : i64
        %c1_i64 = arith.constant 1 : i64
        %c-1_i64 = arith.constant -1 : i64
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [65280], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65280xi64>> -> tensor<65280xi64>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [65280], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65280xi64>> -> tensor<65280xi64>
        %2 = tensor.empty() : tensor<65280xi64>
        %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%0, %1 : tensor<65280xi64>, tensor<65280xi64>) outs(%2 : tensor<65280xi64>) {
        ^bb0(%in: i64, %in_0: i64, %out: i64):
          %4 = arith.cmpi eq, %in, %c0_i64 : i64
          %5 = arith.select %4, %c1_i64, %in : i64
          %6 = arith.divsi %c1_i64, %5 : i64
          %7 = arith.select %4, %c-1_i64, %6 : i64
          %8 = arith.muli %7, %in_0 : i64
          linalg.yield %8 : i64
        } -> tensor<65280xi64>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [65280], strides = [1] : tensor<65280xi64> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65280xi64>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<65280xi64>, %input1: tensor<65280xi64>) -> (%output0: tensor<65280xi64>)"}} {
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<65280xi64>
    %1 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<65280xi64>
    %2 = flow.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_65280_i64(%1, %0) : (tensor<65280xi64>, tensor<65280xi64>) -> tensor<65280xi64>
    %3 = hal.tensor.export %2 "output0" : tensor<65280xi64> -> !hal.buffer_view
    util.return %3 : !hal.buffer_view
  }
}
