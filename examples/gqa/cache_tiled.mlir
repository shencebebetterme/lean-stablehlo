module @jit_update attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x2x64x64xf32>, %arg1: tensor<2x14x64x64xf32>, %arg2: tensor<2x2x1x64xf32>, %arg3: tensor<i32>) -> (tensor<2x2x64x64xf32> {jax.result_info = "result[0]"}, tensor<2x14x64x64xf32> {jax.result_info = "result[1]"}) {
    %c = stablehlo.constant dense<0> : tensor<i32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %0 = stablehlo.dynamic_update_slice %arg0, %arg2, %c, %c_0, %arg3, %c_1 : (tensor<2x2x64x64xf32>, tensor<2x2x1x64xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x2x64x64xf32>
    %1 = stablehlo.broadcast_in_dim %arg2, dims = [0, 2, 3, 4] : (tensor<2x2x1x64xf32>) -> tensor<2x7x2x1x64xf32>
    %2 = stablehlo.reshape %1 : (tensor<2x7x2x1x64xf32>) -> tensor<2x14x1x64xf32>
    %c_2 = stablehlo.constant dense<0> : tensor<i32>
    %c_3 = stablehlo.constant dense<0> : tensor<i32>
    %c_4 = stablehlo.constant dense<0> : tensor<i32>
    %3 = stablehlo.dynamic_update_slice %arg1, %2, %c_2, %c_3, %arg3, %c_4 : (tensor<2x14x64x64xf32>, tensor<2x14x1x64xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x14x64x64xf32>
    return %0, %3 : tensor<2x2x64x64xf32>, tensor<2x14x64x64xf32>
  }
}
