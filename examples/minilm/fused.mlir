module @jit_affine_qkv attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<16x64x384xui8>, %arg1: tensor<ui8>, %arg2: tensor<384x384xi8>, %arg3: tensor<384x384xi8>, %arg4: tensor<384x384xi8>) -> (tensor<16x64x384xi32> {jax.result_info = "result[0]"}, tensor<16x64x384xi32> {jax.result_info = "result[1]"}, tensor<16x64x384xi32> {jax.result_info = "result[2]"}) {
    %0 = stablehlo.convert %arg0 : (tensor<16x64x384xui8>) -> tensor<16x64x384xi16>
    %c = stablehlo.constant dense<128> : tensor<i16>
    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i16>) -> tensor<16x64x384xi16>
    %2 = stablehlo.subtract %0, %1 : tensor<16x64x384xi16>
    %3 = stablehlo.convert %2 : (tensor<16x64x384xi16>) -> tensor<16x64x384xi8>
    %4:3 = call @qkv(%3, %arg2, %arg3, %arg4) : (tensor<16x64x384xi8>, tensor<384x384xi8>, tensor<384x384xi8>, tensor<384x384xi8>) -> (tensor<16x64x384xi32>, tensor<16x64x384xi32>, tensor<16x64x384xi32>)
    %5 = stablehlo.convert %arg1 : (tensor<ui8>) -> tensor<i32>
    %c_0 = stablehlo.constant dense<128> : tensor<i32>
    %6 = stablehlo.subtract %c_0, %5 : tensor<i32>
    %7 = stablehlo.convert %arg2 : (tensor<384x384xi8>) -> tensor<384x384xi32>
    %c_1 = stablehlo.constant dense<0> : tensor<i32>
    %8 = stablehlo.reduce(%7 init: %c_1) applies stablehlo.add across dimensions = [1] : (tensor<384x384xi32>, tensor<i32>) -> tensor<384xi32>
    %9 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<i32>) -> tensor<384xi32>
    %10 = stablehlo.multiply %9, %8 : tensor<384xi32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [2] : (tensor<384xi32>) -> tensor<1x1x384xi32>
    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1, 2] : (tensor<1x1x384xi32>) -> tensor<16x64x384xi32>
    %13 = stablehlo.add %4#0, %12 : tensor<16x64x384xi32>
    %14 = stablehlo.convert %arg3 : (tensor<384x384xi8>) -> tensor<384x384xi32>
    %c_2 = stablehlo.constant dense<0> : tensor<i32>
    %15 = stablehlo.reduce(%14 init: %c_2) applies stablehlo.add across dimensions = [1] : (tensor<384x384xi32>, tensor<i32>) -> tensor<384xi32>
    %16 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<i32>) -> tensor<384xi32>
    %17 = stablehlo.multiply %16, %15 : tensor<384xi32>
    %18 = stablehlo.broadcast_in_dim %17, dims = [2] : (tensor<384xi32>) -> tensor<1x1x384xi32>
    %19 = stablehlo.broadcast_in_dim %18, dims = [0, 1, 2] : (tensor<1x1x384xi32>) -> tensor<16x64x384xi32>
    %20 = stablehlo.add %4#1, %19 : tensor<16x64x384xi32>
    %21 = stablehlo.convert %arg4 : (tensor<384x384xi8>) -> tensor<384x384xi32>
    %c_3 = stablehlo.constant dense<0> : tensor<i32>
    %22 = stablehlo.reduce(%21 init: %c_3) applies stablehlo.add across dimensions = [1] : (tensor<384x384xi32>, tensor<i32>) -> tensor<384xi32>
    %23 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<i32>) -> tensor<384xi32>
    %24 = stablehlo.multiply %23, %22 : tensor<384xi32>
    %25 = stablehlo.broadcast_in_dim %24, dims = [2] : (tensor<384xi32>) -> tensor<1x1x384xi32>
    %26 = stablehlo.broadcast_in_dim %25, dims = [0, 1, 2] : (tensor<1x1x384xi32>) -> tensor<16x64x384xi32>
    %27 = stablehlo.add %4#2, %26 : tensor<16x64x384xi32>
    return %13, %20, %27 : tensor<16x64x384xi32>, tensor<16x64x384xi32>, tensor<16x64x384xi32>
  }
  func.func private @qkv(%arg0: tensor<16x64x384xi8>, %arg1: tensor<384x384xi8>, %arg2: tensor<384x384xi8>, %arg3: tensor<384x384xi8>) -> (tensor<16x64x384xi32>, tensor<16x64x384xi32>, tensor<16x64x384xi32>) {
    %0 = stablehlo.concatenate %arg1, %arg2, %arg3, dim = 0 : (tensor<384x384xi8>, tensor<384x384xi8>, tensor<384x384xi8>) -> tensor<1152x384xi8>
    %1 = stablehlo.dot_general %arg0, %0, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x64x384xi8>, tensor<1152x384xi8>) -> tensor<16x64x1152xi32>
    %2 = stablehlo.slice %1 [0:16, 0:64, 0:384] : (tensor<16x64x1152xi32>) -> tensor<16x64x384xi32>
    %3 = stablehlo.slice %1 [0:16, 0:64, 384:768] : (tensor<16x64x1152xi32>) -> tensor<16x64x384xi32>
    %4 = stablehlo.slice %1 [0:16, 0:64, 768:1152] : (tensor<16x64x1152xi32>) -> tensor<16x64x384xi32>
    return %2, %3, %4 : tensor<16x64x384xi32>, tensor<16x64x384xi32>, tensor<16x64x384xi32>
  }
}
