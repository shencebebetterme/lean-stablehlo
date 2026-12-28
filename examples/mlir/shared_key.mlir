module @jit_shared_key attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x16x2048x64xf32>, %arg1: tensor<2x4096x64xf32>) -> (tensor<2x16x2048x4096xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [1, 2, 3] : (tensor<2x4096x64xf32>) -> tensor<16x2x4096x64xf32>
    %1 = stablehlo.transpose %0, dims = [1, 0, 3, 2] : (tensor<16x2x4096x64xf32>) -> tensor<2x16x64x4096xf32>
    %2 = stablehlo.dot_general %arg0, %1, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<2x16x2048x64xf32>, tensor<2x16x64x4096xf32>) -> tensor<2x16x2048x4096xf32>
    return %2 : tensor<2x16x2048x4096xf32>
  }
}
