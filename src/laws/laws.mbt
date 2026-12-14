// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Validates that an ONNX opset version lies within the inclusive `[min_op, max_op]` range.
pub fn opset_range_valid(
  opset : Int32,
  min_op : Int32,
  max_op : Int32,
) -> Bool where {
  proof_require: min_op >= 1 && min_op <= max_op && max_op <= 100,
  proof_ensure: res => res == (opset >= min_op && opset <= max_op),
} {
  opset >= min_op && opset <= max_op
}

///|
/// MatMul inner contraction dimensions must agree on non-empty matrices.
pub fn matmul_inner_dim_agree(
  k_a : Int32,
  k_b : Int32,
) -> Bool where {
  proof_require: k_a >= 1 && k_b >= 1,
  proof_ensure: res => res == (k_a == k_b),
} {
  k_a == k_b
}

///|
/// Reversing an axis index twice (`rank - 1 - (rank - 1 - axis)`) returns `axis`.
pub fn reverse_axis_involution(
  axis : Int32,
  rank : Int32,
) -> Int32 where {
  proof_require: rank >= 1 && rank <= 16 && axis >= 0 && axis < rank,
  proof_ensure: res => res == axis,
} {
  let rev = rank - 1 - axis
  rank - 1 - rev
}

///|
/// Exact byte length for `n_elems` elements of `elem_bytes` bytes each.
pub fn tensor_byte_len_exact(
  n_elems : Int32,
  elem_bytes : Int32,
) -> Int32 where {
  proof_require: n_elems >= 0 &&
  n_elems <= 1048576 &&
  elem_bytes >= 1 &&
  elem_bytes <= 16,
  proof_ensure: res => res >= 0 && res == n_elems * elem_bytes,
} {
  n_elems * elem_bytes
}
