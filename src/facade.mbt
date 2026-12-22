// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
pub using @proto {
  type DataType,
  type AttrType,
  type Dim,
  type TensorShapeProto,
  type TensorTypeProto,
  type TypeProto,
  type ValueInfoProto,
  type TensorProto,
  type AttributeProto,
  type NodeProto,
  type GraphProto,
  type OpsetId,
  type StringPair,
  type ModelProto,
  type Refused,
  type Exceeded,
  type Broken,
}

///|
pub using @verify {type ShapeInfo, type VerifyReport}

///|
pub using @pass {simplify}

///|
pub using @lower {trait OpLowerer, type LoweredGraph}
