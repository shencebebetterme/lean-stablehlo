module @jit_ordered attributes {jax.uses_shape_polymorphism = false, mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x26x896xui8>, %arg1: tensor<ui8>, %arg2: tensor<896x896xi8>, %arg3: tensor<896xi32>) -> (tensor<1x26x896xi32> {jax.result_info = "result[0]"}) {
    %0 = stablehlo.slice %arg0 [0:1, 0:26, 0:896:2] : (tensor<1x26x896xui8>) -> tensor<1x26x448xui8>
    %1 = stablehlo.convert %0 : (tensor<1x26x448xui8>) -> tensor<1x26x448xi32>
    %2 = stablehlo.slice %arg2 [0:896, 0:896:2] : (tensor<896x896xi8>) -> tensor<896x448xi8>
    %3 = stablehlo.convert %2 : (tensor<896x448xi8>) -> tensor<896x448xi32>
    %4 = stablehlo.broadcast_in_dim %1, dims = [0, 1, 3] : (tensor<1x26x448xi32>) -> tensor<1x26x896x448xi32>
    %5 = stablehlo.broadcast_in_dim %3, dims = [2, 3] : (tensor<896x448xi32>) -> tensor<1x26x896x448xi32>
    %6 = stablehlo.multiply %4, %5 : tensor<1x26x896x448xi32>
    %7 = stablehlo.slice %arg0 [0:1, 0:26, 1:896:2] : (tensor<1x26x896xui8>) -> tensor<1x26x448xui8>
    %8 = stablehlo.convert %7 : (tensor<1x26x448xui8>) -> tensor<1x26x448xi32>
    %9 = stablehlo.slice %arg2 [0:896, 1:896:2] : (tensor<896x896xi8>) -> tensor<896x448xi8>
    %10 = stablehlo.convert %9 : (tensor<896x448xi8>) -> tensor<896x448xi32>
    %11 = stablehlo.broadcast_in_dim %8, dims = [0, 1, 3] : (tensor<1x26x448xi32>) -> tensor<1x26x896x448xi32>
    %12 = stablehlo.broadcast_in_dim %10, dims = [2, 3] : (tensor<896x448xi32>) -> tensor<1x26x896x448xi32>
    %13 = stablehlo.multiply %11, %12 : tensor<1x26x896x448xi32>
    %14 = stablehlo.add %6, %13 : tensor<1x26x896x448xi32>
    %c = stablehlo.constant dense<-32768> : tensor<i32>
    %c_0 = stablehlo.constant dense<32767> : tensor<i32>
    %15 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<1x26x896x448xi32>
    %16 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<1x26x896x448xi32>
    %17 = stablehlo.clamp %15, %14, %16 : tensor<1x26x896x448xi32>
    %18 = stablehlo.convert %17 : (tensor<1x26x896x448xi32>) -> tensor<1x26x896x448xi16>
    %19 = stablehlo.convert %18 : (tensor<1x26x896x448xi16>) -> tensor<1x26x896x448xi32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %20 = stablehlo.reduce(%19 init: %c_1) applies stablehlo.add across dimensions = [3] : (tensor<1x26x896x448xi32>, tensor<i32>) -> tensor<1x26x896xi32>
    %21 = stablehlo.convert %arg1 : (tensor<ui8>) -> tensor<i32>
    %22 = stablehlo.broadcast_in_dim %21, dims = [] : (tensor<i32>) -> tensor<896xi32>
    %23 = stablehlo.multiply %22, %arg3 : tensor<896xi32>
    %24 = stablehlo.broadcast_in_dim %23, dims = [2] : (tensor<896xi32>) -> tensor<1x26x896xi32>
    %25 = stablehlo.subtract %20, %24 : tensor<1x26x896xi32>
    %26 = stablehlo.slice %25 [0:1, 0:26, 0:896] : (tensor<1x26x896xi32>) -> tensor<1x26x896xi32>
    return %26 : tensor<1x26x896xi32>
  }
}
