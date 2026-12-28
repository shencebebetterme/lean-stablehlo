module @jit_program attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<65280xi64>, %arg1: tensor<65280xi64>) -> (tensor<65280xi64> {jax.result_info = "result[0]"}) {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i64>) -> tensor<65280xi64>
    %1 = stablehlo.compare  EQ, %arg1, %0,  SIGNED : (tensor<65280xi64>, tensor<65280xi64>) -> tensor<65280xi1>
    %2 = stablehlo.negate %0 : tensor<65280xi64>
    %3 = stablehlo.compare  EQ, %arg1, %2,  SIGNED : (tensor<65280xi64>, tensor<65280xi64>) -> tensor<65280xi1>
    %4 = stablehlo.or %1, %3 : tensor<65280xi1>
    %c_0 = stablehlo.constant dense<0> : tensor<i64>
    %5 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i64>) -> tensor<65280xi64>
    %6 = stablehlo.select %4, %arg1, %5 : tensor<65280xi1>, tensor<65280xi64>
    %7 = stablehlo.multiply %6, %arg0 : tensor<65280xi64>
    return %7 : tensor<65280xi64>
  }
}
