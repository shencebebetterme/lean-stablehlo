module @jit_quantize attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x27x4864xf32>, %arg1: tensor<ui8>) -> (tensor<1x27x4864xf32> {jax.result_info = "result[0]"}, tensor<1x27x4864xui8> {jax.result_info = "result[1]"}) {
    %cst = stablehlo.constant dense<0.0414243266> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<1x27x4864xf32>
    %1 = stablehlo.divide %arg0, %0 : tensor<1x27x4864xf32>
    %2 = stablehlo.round_nearest_even %1 : tensor<1x27x4864xf32>
    %3 = stablehlo.convert %arg1 : (tensor<ui8>) -> tensor<f32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x27x4864xf32>
    %5 = stablehlo.add %2, %4 : tensor<1x27x4864xf32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %cst_1 = stablehlo.constant dense<2.550000e+02> : tensor<f32>
    %6 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<1x27x4864xf32>
    %7 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<1x27x4864xf32>
    %8 = stablehlo.clamp %6, %5, %7 : tensor<1x27x4864xf32>
    %9 = stablehlo.convert %8 : (tensor<1x27x4864xf32>) -> tensor<1x27x4864xui8>
    return %1, %9 : tensor<1x27x4864xf32>, tensor<1x27x4864xui8>
  }
}
