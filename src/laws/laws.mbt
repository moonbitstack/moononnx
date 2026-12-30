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

///|
/// Dilated convolution/pooling output dimension is strictly positive whenever
/// the padded input covers at least one effective kernel span.
pub fn conv_output_dim_positive(
  in_dim : Int32,
  pad_sum : Int32,
  eff_kernel : Int32,
  stride : Int32,
) -> Int32 where {
  proof_require: in_dim >= 1 &&
  in_dim <= 65536 &&
  pad_sum >= 0 &&
  pad_sum <= 1024 &&
  eff_kernel >= 1 &&
  eff_kernel <= in_dim + pad_sum &&
  stride >= 1 &&
  stride <= 64,
  proof_ensure: res => {
    res >= 1 && res == (in_dim + pad_sum - eff_kernel) / stride + 1
  },
} {
  (in_dim + pad_sum - eff_kernel) / stride + 1
}

///|
/// A `Reshape(-1)` inferred dimension multiplies back to the exact element count
/// when `total` is divisible by `known_prod`.
pub fn reshape_neg1_divisible(
  total : Int32,
  known_prod : Int32,
) -> Int32 where {
  proof_require: total >= 1 &&
  total <= 1048576 &&
  known_prod >= 1 &&
  known_prod <= total &&
  total % known_prod == 0,
  proof_ensure: res => res >= 1 && res * known_prod == total,
} {
  total / known_prod
}

///|
/// External tensor slice `[offset, offset + length)` never overflows 64-bit
/// signed integers or exceeds `file_length`.
pub fn external_data_range_safe(
  offset : Int64,
  length : Int64,
  file_length : Int64,
) -> Bool where {
  proof_require: offset >= 0L && length >= 0L && file_length >= 0L,
  proof_ensure: res => {
    res == (offset <= file_length && length <= file_length - offset)
  },
} {
  offset <= file_length && length <= file_length - offset
}

///|
/// Opset 21 block quantization preserves exact block count when `axis_dim` is
/// divisible by `block_size`.
pub fn block_quant_divisible(
  axis_dim : Int32,
  block_size : Int32,
) -> Int32 where {
  proof_require: axis_dim >= 1 &&
  axis_dim <= 1048576 &&
  block_size >= 1 &&
  block_size <= 1024 &&
  axis_dim % block_size == 0,
  proof_ensure: res => res >= 1 && res * block_size == axis_dim,
} {
  axis_dim / block_size
}

///|
/// Affine symbolic dimension `a * x + b` is strictly monotone for `a >= 1`.
pub fn sym_affine_monotone(
  a : Int32,
  x1 : Int32,
  x2 : Int32,
  b : Int32,
) -> Bool where {
  proof_require: a >= 1 &&
  a <= 64 &&
  x1 >= 0 &&
  x1 < x2 &&
  x2 <= 1024 &&
  b >= 0 &&
  b <= 1024,
  proof_ensure: res => res == true,
} {
  a * x1 + b < a * x2 + b
}

///|
/// Clamping a quantized integer into `[qmin, qmax]` is idempotent.
pub fn qdq_clamp_idempotent(
  q : Int32,
  qmin : Int32,
  qmax : Int32,
) -> Int32 where {
  proof_require: qmin <= qmax,
  proof_ensure: res => {
    res >= qmin &&
    res <= qmax &&
    (q < qmin) == (res == qmin && q < qmin) &&
    (if res < qmin { qmin } else if res > qmax { qmax } else { res }) == res
  },
} {
  if q < qmin {
    qmin
  } else if q > qmax {
    qmax
  } else {
    q
  }
}

///|
/// Contiguous provider partition segments `[s1, e1)` followed by `[e1, e2)` are strictly ordered and acyclic.
pub fn partition_acyclic_ordered(
  s1 : Int32,
  e1 : Int32,
  e2 : Int32,
) -> Bool where {
  proof_require: s1 >= 0 && s1 < e1 && e1 < e2,
  proof_ensure: res => res == true,
} {
  s1 < e1 && e1 < e2
}
