module @jit_qkv attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<16x64x384xi8>, %arg1: tensor<384x384xi8>, %arg2: tensor<384x384xi8>, %arg3: tensor<384x384xi8>) -> (tensor<16x64x384xi32> {jax.result_info = "result[0]"}, tensor<16x64x384xi32> {jax.result_info = "result[1]"}, tensor<16x64x384xi32> {jax.result_info = "result[2]"}) {
    %0 = stablehlo.concatenate %arg1, %arg2, %arg3, dim = 0 : (tensor<384x384xi8>, tensor<384x384xi8>, tensor<384x384xi8>) -> tensor<1152x384xi8>
    %1 = stablehlo.dot_general %arg0, %0, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x64x384xi8>, tensor<1152x384xi8>) -> tensor<16x64x1152xi32>
    %2 = stablehlo.slice %1 [0:16, 0:64, 0:384] : (tensor<16x64x1152xi32>) -> tensor<16x64x384xi32>
    %3 = stablehlo.slice %1 [0:16, 0:64, 384:768] : (tensor<16x64x1152xi32>) -> tensor<16x64x384xi32>
    %4 = stablehlo.slice %1 [0:16, 0:64, 768:1152] : (tensor<16x64x1152xi32>) -> tensor<16x64x384xi32>
    return %3, %2, %4 : tensor<16x64x384xi32>, tensor<16x64x384xi32>, tensor<16x64x384xi32>
  }
}
