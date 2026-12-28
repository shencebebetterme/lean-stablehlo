module @jit_quantize attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<256xf32>) -> (tensor<256xf32> {jax.result_info = "result[0]"}, tensor<256xi8> {jax.result_info = "result[1]"}) {
    %cst = stablehlo.constant dense<1.400000e+01> : tensor<f32>
    %0 = stablehlo.optimization_barrier %cst : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %2 = stablehlo.divide %arg0, %1 : tensor<256xf32>
    %3 = stablehlo.round_nearest_even %2 : tensor<256xf32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %5 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %6 = stablehlo.clamp %4, %3, %5 : tensor<256xf32>
    %7 = stablehlo.convert %6 : (tensor<256xf32>) -> tensor<256xi8>
    return %2, %7 : tensor<256xf32>, tensor<256xi8>
  }
}
