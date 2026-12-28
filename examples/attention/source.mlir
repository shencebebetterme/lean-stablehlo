module @jit_attention attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x14x26x64xf32>, %arg1: tensor<1x2x26x64xf32>, %arg2: tensor<1x2x26x64xf32>, %arg3: tensor<1x1x26x26xf32>) -> (tensor<1x14x26x64xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<1x2x26x64xf32>) -> tensor<1x2x7x26x64xf32>
    %1 = stablehlo.reshape %0 : (tensor<1x2x7x26x64xf32>) -> tensor<1x14x26x64xf32>
    %2 = stablehlo.transpose %1, dims = [0, 1, 3, 2] : (tensor<1x14x26x64xf32>) -> tensor<1x14x64x26xf32>
    %3 = stablehlo.reshape %arg0 : (tensor<1x14x26x64xf32>) -> tensor<14x26x64xf32>
    %4 = stablehlo.dot_general %3, %2, batching_dims = [0] x [1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<14x26x64xf32>, tensor<1x14x64x26xf32>) -> tensor<14x26x1x26xf32>
    %5 = stablehlo.transpose %4, dims = [2, 0, 1, 3] : (tensor<14x26x1x26xf32>) -> tensor<1x14x26x26xf32>
    %6 = stablehlo.broadcast_in_dim %arg3, dims = [0, 1, 2, 3] : (tensor<1x1x26x26xf32>) -> tensor<1x14x26x26xf32>
    %7 = stablehlo.add %5, %6 : tensor<1x14x26x26xf32>
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %8 = stablehlo.reduce(%7 init: %cst) applies stablehlo.maximum across dimensions = [3] : (tensor<1x14x26x26xf32>, tensor<f32>) -> tensor<1x14x26xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %9 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<1x14x26xf32>
    %10 = stablehlo.maximum %9, %8 : tensor<1x14x26xf32>
    %11 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 2] : (tensor<1x14x26xf32>) -> tensor<1x14x26x1xf32>
    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1, 2, 3] : (tensor<1x14x26x1xf32>) -> tensor<1x14x26x26xf32>
    %13 = stablehlo.subtract %7, %12 : tensor<1x14x26x26xf32>
    %14 = stablehlo.exponential %13 : tensor<1x14x26x26xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %15 = stablehlo.reduce(%14 init: %cst_1) applies stablehlo.add across dimensions = [3] : (tensor<1x14x26x26xf32>, tensor<f32>) -> tensor<1x14x26xf32>
    %16 = stablehlo.broadcast_in_dim %15, dims = [0, 1, 2] : (tensor<1x14x26xf32>) -> tensor<1x14x26x1xf32>
    %17 = stablehlo.broadcast_in_dim %16, dims = [0, 1, 2, 3] : (tensor<1x14x26x1xf32>) -> tensor<1x14x26x26xf32>
    %18 = stablehlo.divide %14, %17 : tensor<1x14x26x26xf32>
    %19 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1, 3, 4] : (tensor<1x2x26x64xf32>) -> tensor<1x2x7x26x64xf32>
    %20 = stablehlo.reshape %19 : (tensor<1x2x7x26x64xf32>) -> tensor<1x14x26x64xf32>
    %21 = stablehlo.reshape %18 : (tensor<1x14x26x26xf32>) -> tensor<14x26x26xf32>
    %22 = stablehlo.dot_general %21, %20, batching_dims = [0] x [1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<14x26x26xf32>, tensor<1x14x26x64xf32>) -> tensor<14x26x1x64xf32>
    %23 = stablehlo.transpose %22, dims = [2, 0, 1, 3] : (tensor<14x26x1x64xf32>) -> tensor<1x14x26x64xf32>
    return %23 : tensor<1x14x26x64xf32>
  }
}
