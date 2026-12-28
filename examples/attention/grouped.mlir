module @jit_attention attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x14x26x64xf32>, %arg1: tensor<1x2x26x64xf32>, %arg2: tensor<1x2x26x64xf32>, %arg3: tensor<1x1x26x26xf32>) -> (tensor<1x14x26x64xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] : (tensor<1x2x26x64xf32>) -> tensor<1x2x64x26xf32>
    %1 = stablehlo.reshape %arg0 : (tensor<1x14x26x64xf32>) -> tensor<1x2x7x26x64xf32>
    %2 = stablehlo.dot_general %1, %0, batching_dims = [0, 1] x [0, 1], contracting_dims = [4] x [2], precision = [DEFAULT, DEFAULT] : (tensor<1x2x7x26x64xf32>, tensor<1x2x64x26xf32>) -> tensor<1x2x7x26x26xf32>
    %3 = stablehlo.reshape %2 : (tensor<1x2x7x26x26xf32>) -> tensor<1x14x26x26xf32>
    %4 = stablehlo.broadcast_in_dim %arg3, dims = [0, 1, 2, 3] : (tensor<1x1x26x26xf32>) -> tensor<1x14x26x26xf32>
    %5 = stablehlo.add %3, %4 : tensor<1x14x26x26xf32>
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %6 = stablehlo.reduce(%5 init: %cst) applies stablehlo.maximum across dimensions = [3] : (tensor<1x14x26x26xf32>, tensor<f32>) -> tensor<1x14x26xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %7 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<1x14x26xf32>
    %8 = stablehlo.maximum %7, %6 : tensor<1x14x26xf32>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1, 2] : (tensor<1x14x26xf32>) -> tensor<1x14x26x1xf32>
    %10 = stablehlo.broadcast_in_dim %9, dims = [0, 1, 2, 3] : (tensor<1x14x26x1xf32>) -> tensor<1x14x26x26xf32>
    %11 = stablehlo.subtract %5, %10 : tensor<1x14x26x26xf32>
    %12 = stablehlo.exponential %11 : tensor<1x14x26x26xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %13 = stablehlo.reduce(%12 init: %cst_1) applies stablehlo.add across dimensions = [3] : (tensor<1x14x26x26xf32>, tensor<f32>) -> tensor<1x14x26xf32>
    %14 = stablehlo.broadcast_in_dim %13, dims = [0, 1, 2] : (tensor<1x14x26xf32>) -> tensor<1x14x26x1xf32>
    %15 = stablehlo.broadcast_in_dim %14, dims = [0, 1, 2, 3] : (tensor<1x14x26x1xf32>) -> tensor<1x14x26x26xf32>
    %16 = stablehlo.divide %12, %15 : tensor<1x14x26x26xf32>
    %17 = stablehlo.reshape %16 : (tensor<1x14x26x26xf32>) -> tensor<1x2x7x26x26xf32>
    %18 = stablehlo.dot_general %17, %arg2, batching_dims = [0, 1] x [0, 1], contracting_dims = [4] x [2], precision = [DEFAULT, DEFAULT] : (tensor<1x2x7x26x26xf32>, tensor<1x2x26x64xf32>) -> tensor<1x2x7x26x64xf32>
    %19 = stablehlo.reshape %18 : (tensor<1x2x7x26x64xf32>) -> tensor<1x14x26x64xf32>
    return %19 : tensor<1x14x26x64xf32>
  }
}
