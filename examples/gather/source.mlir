module @jit_ordered attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x3x4xui8>, %arg1: tensor<ui8>, %arg2: tensor<2x4xi8>, %arg3: tensor<1x4xi8>) -> (tensor<1x3x2xi32> {jax.result_info = "result[0]"}, tensor<1x3x1xi32> {jax.result_info = "result[1]"}) {
    %c = stablehlo.constant dense<[1, 2, 0, 3]> : tensor<4xi32>
    %0 = stablehlo.broadcast_in_dim %c, dims = [0] : (tensor<4xi32>) -> tensor<4x1xi32>
    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3, 1>}> : (tensor<1x3x4xui8>, tensor<4x1xi32>) -> tensor<1x3x4xui8>
    %2 = stablehlo.convert %1 : (tensor<1x3x4xui8>) -> tensor<1x3x4xi16>
    %c_0 = stablehlo.constant dense<128> : tensor<i16>
    %3 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i16>) -> tensor<1x3x4xi16>
    %4 = stablehlo.subtract %2, %3 : tensor<1x3x4xi16>
    %5 = stablehlo.convert %4 : (tensor<1x3x4xi16>) -> tensor<1x3x4xi8>
    %6 = stablehlo.convert %arg1 : (tensor<ui8>) -> tensor<i32>
    %c_1 = stablehlo.constant dense<128> : tensor<i32>
    %7 = stablehlo.subtract %c_1, %6 : tensor<i32>
    %8 = stablehlo.dot_general %5, %arg2, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1x3x4xi8>, tensor<2x4xi8>) -> tensor<1x3x2xi32>
    %9 = stablehlo.convert %arg2 : (tensor<2x4xi8>) -> tensor<2x4xi32>
    %c_2 = stablehlo.constant dense<0> : tensor<i32>
    %10 = stablehlo.reduce(%9 init: %c_2) applies stablehlo.add across dimensions = [1] : (tensor<2x4xi32>, tensor<i32>) -> tensor<2xi32>
    %11 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<i32>) -> tensor<2xi32>
    %12 = stablehlo.multiply %11, %10 : tensor<2xi32>
    %13 = stablehlo.broadcast_in_dim %12, dims = [2] : (tensor<2xi32>) -> tensor<1x1x2xi32>
    %14 = stablehlo.broadcast_in_dim %13, dims = [0, 1, 2] : (tensor<1x1x2xi32>) -> tensor<1x3x2xi32>
    %15 = stablehlo.add %8, %14 : tensor<1x3x2xi32>
    %16 = stablehlo.dot_general %5, %arg3, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1x3x4xi8>, tensor<1x4xi8>) -> tensor<1x3x1xi32>
    %17 = stablehlo.convert %arg3 : (tensor<1x4xi8>) -> tensor<1x4xi32>
    %c_3 = stablehlo.constant dense<0> : tensor<i32>
    %18 = stablehlo.reduce(%17 init: %c_3) applies stablehlo.add across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %19 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %20 = stablehlo.multiply %19, %18 : tensor<1xi32>
    %21 = stablehlo.broadcast_in_dim %20, dims = [2] : (tensor<1xi32>) -> tensor<1x1x1xi32>
    %22 = stablehlo.broadcast_in_dim %21, dims = [0, 1, 2] : (tensor<1x1x1xi32>) -> tensor<1x3x1xi32>
    %23 = stablehlo.add %16, %22 : tensor<1x3x1xi32>
    return %15, %23 : tensor<1x3x2xi32>, tensor<1x3x1xi32>
  }
}
