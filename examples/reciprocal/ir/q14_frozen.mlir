module @jit_quantize attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<256xf32>) -> (tensor<256xf32> {jax.result_info = "result[0]"}, tensor<256xi8> {jax.result_info = "result[1]"}) {
    %cst = stablehlo.constant dense<1.400000e+01> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1 = stablehlo.divide %arg0, %0 : tensor<256xf32>
    %2 = stablehlo.round_nearest_even %1 : tensor<256xf32>
    %cst_0 = stablehlo.constant dense<-1.280000e+02> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.270000e+02> : tensor<f32>
    %3 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %4 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %5 = stablehlo.clamp %3, %2, %4 : tensor<256xf32>
    %6 = stablehlo.convert %5 : (tensor<256xf32>) -> tensor<256xi8>
    return %1, %6 : tensor<256xf32>, tensor<256xi8>
  }
}
