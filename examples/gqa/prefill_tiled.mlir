module @jit_direct attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x14x26x64xf32>, %arg1: tensor<1x2x64x26xf32>) -> (tensor<1x14x26x26xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.reshape %arg0 : (tensor<1x14x26x64xf32>) -> tensor<1x7x2x26x64xf32>
    %1 = stablehlo.transpose %0, dims = [0, 2, 1, 3, 4] : (tensor<1x7x2x26x64xf32>) -> tensor<1x2x7x26x64xf32>
    %2 = stablehlo.dot_general %1, %arg1, batching_dims = [0, 1] x [0, 1], contracting_dims = [4] x [2], precision = [DEFAULT, DEFAULT] : (tensor<1x2x7x26x64xf32>, tensor<1x2x64x26xf32>) -> tensor<1x2x7x26x26xf32>
    %3 = stablehlo.transpose %2, dims = [0, 2, 1, 3, 4] : (tensor<1x2x7x26x26xf32>) -> tensor<1x7x2x26x26xf32>
    %4 = stablehlo.reshape %3 : (tensor<1x7x2x26x26xf32>) -> tensor<1x14x26x26xf32>
    return %4 : tensor<1x14x26x26xf32>
  }
}
