// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open seam for pluggable execution providers (`CpuSimd`, `WebGpu`, `WebNn`, or custom NPU backends).
pub(open) trait ExecutionProvider {
  fn name(Self) -> String
  fn supports(Self, op_type : String, domain : String) -> Bool
  fn backend(Self) -> &@backend.Backend
}

///|
/// Wraps any `&@backend.Backend` (e.g. `moonggml/cpu`, `moonggml/wgpu`, or `moonwnpu`)
/// as an `ExecutionProvider` with zero circular dependencies.
pub struct GgmlProvider {
  provider_name : String
  inner : &@backend.Backend
  supported_ops : Array[String]?
}

///|
/// Creates a `GgmlProvider` wrapping a `moonggml` backend.
pub fn GgmlProvider::new(
  name : String,
  backend : &@backend.Backend,
  supported_ops? : Array[String],
) -> GgmlProvider {
  { provider_name: name, inner: backend, supported_ops, }
}

///|
/// Creates the default CPU SIMD `ExecutionProvider`.
pub fn GgmlProvider::cpu_simd(vector~ : Bool = true) -> GgmlProvider {
  GgmlProvider::new("CpuSimd", @cpu.Cpu::new(vector~))
}

///|
pub impl ExecutionProvider for GgmlProvider with fn name(self) {
  self.provider_name
}

///|
pub impl ExecutionProvider for GgmlProvider with fn supports(
  self,
  op_type,
  _domain,
) {
  match self.supported_ops {
    Some(list) => list.contains(op_type)
    None => true
  }
}

///|
pub impl ExecutionProvider for GgmlProvider with fn backend(self) {
  self.inner
}
