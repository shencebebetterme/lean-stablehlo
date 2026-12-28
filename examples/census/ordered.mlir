module @jit_ordered attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x3x4xui8>, %arg1: tensor<ui8>, %arg2: tensor<3x4xi8>, %arg3: tensor<3xi32>) -> (tensor<1x3x2xi32> {jax.result_info = "result[0]"}, tensor<1x3x1xi32> {jax.result_info = "result[1]"}) {
    %c = stablehlo.constant dense<[1, 2, 0, 3]> : tensor<4xi32>
    %0 = stablehlo.broadcast_in_dim %c, dims = [0] : (tensor<4xi32>) -> tensor<4x1xi32>
    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3, 1>}> : (tensor<1x3x4xui8>, tensor<4x1xi32>) -> tensor<1x3x4xui8>
    %2 = stablehlo.slice %1 [0:1, 0:3, 0:4:2] : (tensor<1x3x4xui8>) -> tensor<1x3x2xui8>
    %3 = stablehlo.convert %2 : (tensor<1x3x2xui8>) -> tensor<1x3x2xi32>
    %4 = stablehlo.slice %arg2 [0:3, 0:4:2] : (tensor<3x4xi8>) -> tensor<3x2xi8>
    %5 = stablehlo.convert %4 : (tensor<3x2xi8>) -> tensor<3x2xi32>
    %6 = stablehlo.broadcast_in_dim %3, dims = [0, 1, 3] : (tensor<1x3x2xi32>) -> tensor<1x3x3x2xi32>
    %7 = stablehlo.broadcast_in_dim %5, dims = [2, 3] : (tensor<3x2xi32>) -> tensor<1x3x3x2xi32>
    %8 = stablehlo.multiply %6, %7 : tensor<1x3x3x2xi32>
    %9 = stablehlo.slice %1 [0:1, 0:3, 1:4:2] : (tensor<1x3x4xui8>) -> tensor<1x3x2xui8>
    %10 = stablehlo.convert %9 : (tensor<1x3x2xui8>) -> tensor<1x3x2xi32>
    %11 = stablehlo.slice %arg2 [0:3, 1:4:2] : (tensor<3x4xi8>) -> tensor<3x2xi8>
    %12 = stablehlo.convert %11 : (tensor<3x2xi8>) -> tensor<3x2xi32>
    %13 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 3] : (tensor<1x3x2xi32>) -> tensor<1x3x3x2xi32>
    %14 = stablehlo.broadcast_in_dim %12, dims = [2, 3] : (tensor<3x2xi32>) -> tensor<1x3x3x2xi32>
    %15 = stablehlo.multiply %13, %14 : tensor<1x3x3x2xi32>
    %16 = stablehlo.add %8, %15 : tensor<1x3x3x2xi32>
    %c_0 = stablehlo.constant dense<-32768> : tensor<i32>
    %c_1 = stablehlo.constant dense<32767> : tensor<i32>
    %17 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<1x3x3x2xi32>
    %18 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<i32>) -> tensor<1x3x3x2xi32>
    %19 = stablehlo.clamp %17, %16, %18 : tensor<1x3x3x2xi32>
    %20 = stablehlo.convert %19 : (tensor<1x3x3x2xi32>) -> tensor<1x3x3x2xi16>
    %21 = stablehlo.convert %20 : (tensor<1x3x3x2xi16>) -> tensor<1x3x3x2xi32>
    %c_2 = stablehlo.constant dense<0> : tensor<i32>
    %22 = stablehlo.reduce(%21 init: %c_2) applies stablehlo.add across dimensions = [3] : (tensor<1x3x3x2xi32>, tensor<i32>) -> tensor<1x3x3xi32>
    %23 = stablehlo.convert %arg1 : (tensor<ui8>) -> tensor<i32>
    %24 = stablehlo.broadcast_in_dim %23, dims = [] : (tensor<i32>) -> tensor<3xi32>
    %25 = stablehlo.multiply %24, %arg3 : tensor<3xi32>
    %26 = stablehlo.broadcast_in_dim %25, dims = [2] : (tensor<3xi32>) -> tensor<1x3x3xi32>
    %27 = stablehlo.subtract %22, %26 : tensor<1x3x3xi32>
    %28 = stablehlo.slice %27 [0:1, 0:3, 0:2] : (tensor<1x3x3xi32>) -> tensor<1x3x2xi32>
    %29 = stablehlo.slice %27 [0:1, 0:3, 2:3] : (tensor<1x3x3xi32>) -> tensor<1x3x1xi32>
    return %28, %29 : tensor<1x3x2xi32>, tensor<1x3x1xi32>
  }
}
