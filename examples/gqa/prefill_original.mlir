module @jit_repeated attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x14x26x64xf32>, %arg1: tensor<1x2x64x26xf32>) -> (tensor<1x14x26x26xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<1x2x64x26xf32>) -> tensor<1x2x7x64x26xf32>
    %1 = stablehlo.reshape %0 : (tensor<1x2x7x64x26xf32>) -> tensor<1x14x64x26xf32>
    %2 = stablehlo.dot_general %arg0, %1, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<1x14x26x64xf32>, tensor<1x14x64x26xf32>) -> tensor<1x14x26x26xf32>
    return %2 : tensor<1x14x26x26xf32>
  }
}
