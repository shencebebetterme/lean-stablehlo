module @jit_mask_before attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4096x4096xf16>) -> (tensor<4x4096x32x4096xf16> {jax.result_info = "result"}) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 3] : (tensor<4096x4096xf16>) -> tensor<4x32x4096x4096xf16>
    %1 = stablehlo.transpose %0, dims = [0, 2, 1, 3] : (tensor<4x32x4096x4096xf16>) -> tensor<4x4096x32x4096xf16>
    return %1 : tensor<4x4096x32x4096xf16>
  }
}
