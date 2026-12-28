module @jit_cycle_after attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x2x2xi32>) -> (tensor<2x2x2xi32> {jax.result_info = "result"}) {
    return %arg0 : tensor<2x2x2xi32>
  }
}
