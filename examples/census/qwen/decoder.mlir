module @jit_decode attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x4x896xi32>) -> (tensor<1x896xi32> {jax.result_info = "result"}) {
    %c = stablehlo.constant dense<255> : tensor<i32>
    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<1x4x896xi32>
    %1 = stablehlo.remainder %arg0, %0 : tensor<1x4x896xi32>
    %c_0 = stablehlo.constant dense<510> : tensor<i32>
    %2 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<1x4x896xi32>
    %c_1 = stablehlo.constant dense<2> : tensor<i32>
    %3 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<i32>) -> tensor<1x4x896xi32>
    %4 = stablehlo.multiply %3, %1 : tensor<1x4x896xi32>
    %5 = stablehlo.subtract %2, %4 : tensor<1x4x896xi32>
    %c_2 = stablehlo.constant dense<255> : tensor<i32>
    %6 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<i32>) -> tensor<1x4x896xi32>
    %7 = stablehlo.remainder %5, %6 : tensor<1x4x896xi32>
    %8 = stablehlo.slice %7 [0:1, 2:4, 0:896] : (tensor<1x4x896xi32>) -> tensor<1x2x896xi32>
    %c_3 = stablehlo.constant dense<0> : tensor<i32>
    %9 = stablehlo.reduce(%8 init: %c_3) applies stablehlo.add across dimensions = [1] : (tensor<1x2x896xi32>, tensor<i32>) -> tensor<1x896xi32>
    return %9 : tensor<1x896xi32>
  }
}
