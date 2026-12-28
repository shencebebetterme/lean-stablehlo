module @jit_swap_free_axes attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4x3xf32>, %arg1: tensor<2x2x3xf32>) -> (tensor<4x2x2xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2] : (tensor<2x2x3xf32>) -> tensor<2x2x3xf32>
    %1 = stablehlo.dot_general %arg0, %0, contracting_dims = [1] x [2], precision = [DEFAULT, DEFAULT] : (tensor<4x3xf32>, tensor<2x2x3xf32>) -> tensor<4x2x2xf32>
    return %1 : tensor<4x2x2xf32>
  }
}
