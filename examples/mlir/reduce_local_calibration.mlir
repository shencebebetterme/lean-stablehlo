module @jit_local_calibration attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<4194304x128xi8>, %arg1: tensor<4194304x128xi8>, %arg2: tensor<4194304x128xi8>, %arg3: tensor<4194304x128xi8>) -> (tensor<128xi32> {jax.result_info = "result"}) {
    %0 = stablehlo.convert %arg0 : (tensor<4194304x128xi8>) -> tensor<4194304x128xi32>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %1 = stablehlo.reduce(%0 init: %c) applies stablehlo.add across dimensions = [0] : (tensor<4194304x128xi32>, tensor<i32>) -> tensor<128xi32>
    %2 = stablehlo.convert %arg1 : (tensor<4194304x128xi8>) -> tensor<4194304x128xi32>
    %c_0 = stablehlo.constant dense<0> : tensor<i32>
    %3 = stablehlo.reduce(%2 init: %c_0) applies stablehlo.add across dimensions = [0] : (tensor<4194304x128xi32>, tensor<i32>) -> tensor<128xi32>
    %4 = stablehlo.add %1, %3 : tensor<128xi32>
    %5 = stablehlo.convert %arg2 : (tensor<4194304x128xi8>) -> tensor<4194304x128xi32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %6 = stablehlo.reduce(%5 init: %c_1) applies stablehlo.add across dimensions = [0] : (tensor<4194304x128xi32>, tensor<i32>) -> tensor<128xi32>
    %7 = stablehlo.convert %arg3 : (tensor<4194304x128xi8>) -> tensor<4194304x128xi32>
    %c_2 = stablehlo.constant dense<0> : tensor<i32>
    %8 = stablehlo.reduce(%7 init: %c_2) applies stablehlo.add across dimensions = [0] : (tensor<4194304x128xi32>, tensor<i32>) -> tensor<128xi32>
    %9 = stablehlo.add %6, %8 : tensor<128xi32>
    %10 = stablehlo.add %4, %9 : tensor<128xi32>
    return %10 : tensor<128xi32>
  }
}
