module @jit_broadcast_cycle attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x2xi32>) -> (tensor<2x2x2xi32> {jax.result_info = "result"}) {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<2x2xi32>) -> tensor<2x2x2xi32>
    %1 = stablehlo.transpose %0, dims = [1, 2, 0] : (tensor<2x2x2xi32>) -> tensor<2x2x2xi32>
    return %1 : tensor<2x2x2xi32>
  }
}
