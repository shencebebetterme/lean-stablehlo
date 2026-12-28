module @jit_attention attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x4x1x8xf32>, %arg1: tensor<2x2x2x8xf32>, %arg2: tensor<2x2x2x8xf32>, %arg3: tensor<2x1x1x2xf32>) -> (tensor<2x4x1x8xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<2x2x2x8xf32>) -> tensor<2x2x2x2x8xf32>
    %1 = stablehlo.reshape %0 : (tensor<2x2x2x2x8xf32>) -> tensor<2x4x2x8xf32>
    %2 = stablehlo.transpose %1, dims = [0, 1, 3, 2] : (tensor<2x4x2x8xf32>) -> tensor<2x4x8x2xf32>
    %3 = stablehlo.dot_general %arg0, %2, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<2x4x1x8xf32>, tensor<2x4x8x2xf32>) -> tensor<2x4x1x2xf32>
    %4 = stablehlo.broadcast_in_dim %arg3, dims = [0, 1, 2, 3] : (tensor<2x1x1x2xf32>) -> tensor<2x4x1x2xf32>
    %5 = stablehlo.add %3, %4 : tensor<2x4x1x2xf32>
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %6 = stablehlo.reduce(%5 init: %cst) applies stablehlo.maximum across dimensions = [3] : (tensor<2x4x1x2xf32>, tensor<f32>) -> tensor<2x4x1xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %7 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<2x4x1xf32>
    %8 = stablehlo.maximum %7, %6 : tensor<2x4x1xf32>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1, 2] : (tensor<2x4x1xf32>) -> tensor<2x4x1x1xf32>
    %10 = stablehlo.broadcast_in_dim %9, dims = [0, 1, 2, 3] : (tensor<2x4x1x1xf32>) -> tensor<2x4x1x2xf32>
    %11 = stablehlo.subtract %5, %10 : tensor<2x4x1x2xf32>
    %12 = stablehlo.exponential %11 : tensor<2x4x1x2xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %13 = stablehlo.reduce(%12 init: %cst_1) applies stablehlo.add across dimensions = [3] : (tensor<2x4x1x2xf32>, tensor<f32>) -> tensor<2x4x1xf32>
    %14 = stablehlo.broadcast_in_dim %13, dims = [0, 1, 2] : (tensor<2x4x1xf32>) -> tensor<2x4x1x1xf32>
    %15 = stablehlo.broadcast_in_dim %14, dims = [0, 1, 2, 3] : (tensor<2x4x1x1xf32>) -> tensor<2x4x1x2xf32>
    %16 = stablehlo.divide %12, %15 : tensor<2x4x1x2xf32>
    %17 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1, 3, 4] : (tensor<2x2x2x8xf32>) -> tensor<2x2x2x2x8xf32>
    %18 = stablehlo.reshape %17 : (tensor<2x2x2x2x8xf32>) -> tensor<2x4x2x8xf32>
    %19 = stablehlo.dot_general %16, %18, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<2x4x1x2xf32>, tensor<2x4x2x8xf32>) -> tensor<2x4x1x8xf32>
    return %19 : tensor<2x4x1x8xf32>
  }
}
