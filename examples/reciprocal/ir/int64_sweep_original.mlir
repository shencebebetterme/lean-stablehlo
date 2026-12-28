module @jit_program attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<65280xi64>, %arg1: tensor<65280xi64>) -> (tensor<65280xi64> {jax.result_info = "result[0]"}) {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i64>) -> tensor<65280xi64>
    %1 = stablehlo.divide %0, %arg1 : tensor<65280xi64>
    %2 = stablehlo.multiply %1, %arg0 : tensor<65280xi64>
    return %2 : tensor<65280xi64>
  }
}
