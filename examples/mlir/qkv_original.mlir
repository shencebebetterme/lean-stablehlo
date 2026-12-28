module @jit_qkv attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<16x64x384xi8>, %arg1: tensor<384x384xi8>, %arg2: tensor<384x384xi8>, %arg3: tensor<384x384xi8>) -> (tensor<16x64x384xi32> {jax.result_info = "result[0]"}, tensor<16x64x384xi32> {jax.result_info = "result[1]"}, tensor<16x64x384xi32> {jax.result_info = "result[2]"}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x64x384xi8>, tensor<384x384xi8>) -> tensor<16x64x384xi32>
    %1 = stablehlo.dot_general %arg0, %arg2, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x64x384xi8>, tensor<384x384xi8>) -> tensor<16x64x384xi32>
    %2 = stablehlo.dot_general %arg0, %arg3, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x64x384xi8>, tensor<384x384xi8>) -> tensor<16x64x384xi32>
    return %0, %1, %2 : tensor<16x64x384xi32>, tensor<16x64x384xi32>, tensor<16x64x384xi32>
  }
}
