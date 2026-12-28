module @jit_calibration attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4194304x128xi8>, %arg1: tensor<4194304x128xi8>, %arg2: tensor<4194304x128xi8>, %arg3: tensor<4194304x128xi8>) -> (tensor<128xi32> {jax.result_info = "result"}) {
    %0 = stablehlo.concatenate %arg0, %arg1, %arg2, %arg3, dim = 0 : (tensor<4194304x128xi8>, tensor<4194304x128xi8>, tensor<4194304x128xi8>, tensor<4194304x128xi8>) -> tensor<16777216x128xi8>
    %1 = stablehlo.convert %0 : (tensor<16777216x128xi8>) -> tensor<16777216x128xi32>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %2 = stablehlo.reduce(%1 init: %c) applies stablehlo.add across dimensions = [0] : (tensor<16777216x128xi32>, tensor<i32>) -> tensor<128xi32>
    return %2 : tensor<128xi32>
  }
}
