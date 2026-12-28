module @jit_ordered attributes {jax.uses_shape_polymorphism = false, mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x26x896xui8>, %arg1: tensor<ui8>, %arg2: tensor<9728x896xi8>, %arg3: tensor<9728xi32>) -> (tensor<1x26x4864xi32> {jax.result_info = "result[0]"}, tensor<1x26x4864xi32> {jax.result_info = "result[1]"}) {
    %0 = stablehlo.convert %arg0 : (tensor<1x26x896xui8>) -> tensor<1x26x896xi16>
    %c = stablehlo.constant dense<128> : tensor<i16>
    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i16>) -> tensor<1x26x896xi16>
    %2 = stablehlo.subtract %0, %1 : tensor<1x26x896xi16>
    %3 = stablehlo.convert %2 : (tensor<1x26x896xi16>) -> tensor<1x26x896xi8>
    %4 = stablehlo.dot_general %3, %arg2, contracting_dims = [2] x [1] : (tensor<1x26x896xi8>, tensor<9728x896xi8>) -> tensor<1x26x9728xi32>
    %5 = stablehlo.convert %arg1 : (tensor<ui8>) -> tensor<i32>
    %c_0 = stablehlo.constant dense<128> : tensor<i32>
    %6 = stablehlo.subtract %c_0, %5 : tensor<i32>
    %7 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<i32>) -> tensor<9728xi32>
    %8 = stablehlo.multiply %7, %arg3 : tensor<9728xi32>
    %9 = stablehlo.broadcast_in_dim %8, dims = [2] : (tensor<9728xi32>) -> tensor<1x1x9728xi32>
    %10 = stablehlo.broadcast_in_dim %9, dims = [0, 1, 2] : (tensor<1x1x9728xi32>) -> tensor<1x26x9728xi32>
    %11 = stablehlo.add %4, %10 : tensor<1x26x9728xi32>
    %12 = stablehlo.slice %11 [0:1, 0:26, 0:4864] : (tensor<1x26x9728xi32>) -> tensor<1x26x4864xi32>
    %13 = stablehlo.slice %11 [0:1, 0:26, 4864:9728] : (tensor<1x26x9728xi32>) -> tensor<1x26x4864xi32>
    return %12, %13 : tensor<1x26x4864xi32>, tensor<1x26x4864xi32>
  }
}
