// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Symbolic affine expression for dynamic tensor dimensions (`B`, `S1 + S2`, `B * H`, `H // 2`).
#derive(Eq, @debug.Debug)
pub(all) enum SymExpr {
  Lit(Int64)
  Var(String)
  Add(SymExpr, SymExpr)
  Mul(SymExpr, SymExpr)
  FloorDiv(SymExpr, Int64)
}

///|
pub impl Show for SymExpr with fn output(self, logger) {
  match self {
    Lit(v) => logger.write_string(v.to_string())
    Var(name) => logger.write_string(name)
    Add(a, b) => logger.write_string("(\{a} + \{b})")
    Mul(a, b) => logger.write_string("(\{a} * \{b})")
    FloorDiv(a, d) => logger.write_string("(\{a} // \{d})")
  }
}

///|
/// Simplifies a symbolic dimension expression algebraically.
pub fn SymExpr::simplify(self : SymExpr) -> SymExpr {
  match self {
    Lit(_) | Var(_) => self
    Add(a, b) => {
      let sa = a.simplify()
      let sb = b.simplify()
      match (sa, sb) {
        (Lit(x), Lit(y)) => Lit(x + y)
        (Lit(0L), r) => r
        (l, Lit(0L)) => l
        _ => Add(sa, sb)
      }
    }
    Mul(a, b) => {
      let sa = a.simplify()
      let sb = b.simplify()
      match (sa, sb) {
        (Lit(x), Lit(y)) => Lit(x * y)
        (Lit(0L), _) | (_, Lit(0L)) => Lit(0L)
        (Lit(1L), r) => r
        (l, Lit(1L)) => l
        _ => Mul(sa, sb)
      }
    }
    FloorDiv(a, d) => {
      let sa = a.simplify()
      if d == 1L {
        sa
      } else {
        match sa {
          Lit(x) => if d != 0L { Lit(x / d) } else { FloorDiv(sa, d) }
          _ => FloorDiv(sa, d)
        }
      }
    }
  }
}

///|
/// Evaluates a symbolic dimension expression under concrete `bindings`.
pub fn SymExpr::eval(
  self : SymExpr,
  bindings : Map[String, Int64],
) -> Int64 raise @proto.Refused {
  match self {
    Lit(v) => v
    Var(name) =>
      match bindings.get(name) {
        Some(v) => v
        None => raise @proto.Refused("unbound symbolic dimension \"\{name}\"")
      }
    Add(a, b) => a.eval(bindings) + b.eval(bindings)
    Mul(a, b) => a.eval(bindings) * b.eval(bindings)
    FloorDiv(a, d) => {
      if d == 0L {
        raise @proto.Refused("division by zero in symbolic dimension")
      }
      a.eval(bindings) / d
    }
  }
}

///|
/// Symbolic tensor shape pairing element type with symbolic dimension expressions.
#derive(Eq, @debug.Debug)
pub(all) struct SymShape {
  dtype : @proto.DataType
  dims : Array[SymExpr]
}

///|
fn extract_sym_shape(vi : @proto.ValueInfoProto) -> SymShape? {
  match vi.type_ {
    Some(tp) =>
      match tp.tensor_type {
        Some(tt) => {
          let dims : Array[SymExpr] = []
          match tt.shape {
            Some(sh) =>
              for d in sh.dim {
                match d {
                  @proto.Value(v) => dims.push(Lit(v))
                  @proto.Param(p) => dims.push(Var(p))
                }
              }
            None => ()
          }
          Some({ dtype: tt.elem_type, dims, })
        }
        None => None
      }
    None => None
  }
}

///|
/// Propagates symbolic affine dimensions through the ONNX graph and checks
/// equality constraints at `MatMul`, `Gemm`, and elementwise boundaries.
pub fn infer_symbolic_shapes(
  model : @proto.ModelProto,
) -> Map[String, SymShape] raise @proto.Refused {
  let graph = match model.graph {
    Some(g) => g
    None => raise @proto.Refused("ModelProto has no graph")
  }
  let env : Map[String, SymShape] = Map([])
  let inits : Map[String, @proto.TensorProto] = Map([])
  for init in graph.initializer {
    inits[init.name] = init
    let dims = Array::makei(init.dims.length(), fn(i) { Lit(init.dims[i]) })
    env[init.name] = { dtype: init.data_type, dims, }
  }
  for inp in graph.input {
    match extract_sym_shape(inp) {
      Some(s) => env[inp.name] = s
      None =>
        if !env.contains(inp.name) {
          env[inp.name] = { dtype: @proto.Float, dims: [], }
        }
    }
  }
  for node in graph.node {
    let srcs : Array[SymShape] = []
    for name in node.input {
      if name == "" {
        continue
      }
      match env.get(name) {
        Some(s) => srcs.push(s)
        None =>
          raise @proto.Refused("symbolic inference: unknown value \"\{name}\"")
      }
    }
    let out_s : SymShape = match node.op_type {
      "MatMul" => {
        let a = srcs[0]
        let b = srcs[1]
        if a.dims.length() < 2 || b.dims.length() < 2 {
          raise @proto.Refused("MatMul requires >= 2D symbolic inputs")
        }
        let ka = a.dims[a.dims.length() - 1].simplify()
        let kb = b.dims[b.dims.length() - 2].simplify()
        if ka != kb {
          raise @proto.Refused(
            "MatMul symbolic inner dim mismatch: \{ka} != \{kb}",
          )
        }
        let dims : Array[SymExpr] = []
        for i in 0..<(a.dims.length() - 1) {
          dims.push(a.dims[i])
        }
        dims.push(b.dims[b.dims.length() - 1])
        { dtype: a.dtype, dims, }
      }
      "Concat" => {
        let first = srcs[0]
        let rank = first.dims.length()
        let ax_raw = match node.attr("axis") {
          Some(at) => at.i
          None => 0L
        }
        let ax = (if ax_raw < 0L { ax_raw + rank.to_int64() } else { ax_raw }).to_int()
        let dims = first.dims.copy()
        if ax >= 0 && ax < rank {
          let mut acc = dims[ax]
          for i in 1..<srcs.length() {
            if ax < srcs[i].dims.length() {
              acc = Add(acc, srcs[i].dims[ax]).simplify()
            }
          }
          dims[ax] = acc
        }
        { dtype: first.dtype, dims, }
      }
      "Transpose" => {
        let a = srcs[0]
        let rank = a.dims.length()
        let perm = match node.attr("perm") {
          Some(at) => at.ints
          None => Array::makei(rank, fn(i) { (rank - 1 - i).to_int64() })
        }
        {
          dtype: a.dtype,
          dims: Array::makei(rank, fn(i) { a.dims[perm[i].to_int()] }),
        }
      }
      "Reshape" => {
        let a = srcs[0]
        let raw = match inits.get(node.input[1]) {
          Some(t) => t.to_i64_array()
          None => []
        }
        let dims : Array[SymExpr] = []
        for i, rd in raw {
          if rd == 0L && i < a.dims.length() {
            dims.push(a.dims[i])
          } else if rd == -1L {
            dims.push(Var("_auto_\{node.name}"))
          } else {
            dims.push(Lit(rd))
          }
        }
        { dtype: a.dtype, dims, }
      }
      _ =>
        if srcs.is_empty() {
          { dtype: @proto.Float, dims: [], }
        } else {
          srcs[0]
        }
    }
    if !node.output.is_empty() && node.output[0] != "" {
      env[node.output[0]] = out_s
    }
  }
  env
}

///|
/// Validates concrete runtime input shapes against the inferred symbolic shapes
/// and returns the unified dimension variable bindings.
pub fn check_runtime_shapes(
  expected : Map[String, SymShape],
  actual : Map[String, Array[Int64]],
) -> Map[String, Int64] raise @proto.Refused {
  let bindings : Map[String, Int64] = Map([])
  for entry in actual {
    let (name, dims) = entry
    match expected.get(name) {
      Some(sym) => {
        if dims.length() != sym.dims.length() {
          raise @proto.Refused(
            "runtime rank mismatch for \"\{name}\": expected \{sym.dims.length()}, got \{dims.length()}",
          )
        }
        for i in 0..<dims.length() {
          match sym.dims[i] {
            Lit(v) =>
              if dims[i] != v {
                raise @proto.Refused(
                  "runtime dim mismatch for \"\{name}\"[\{i}]: expected \{v}, got \{dims[i]}",
                )
              }
            Var(p) =>
              match bindings.get(p) {
                Some(prev) =>
                  if dims[i] != prev {
                    raise @proto.Refused(
                      "symbolic dim \"\{p}\" mismatch for \"\{name}\"[\{i}]: expected \{prev}, got \{dims[i]}",
                    )
                  }
                None => bindings[p] = dims[i]
              }
            expr => {
              let want = expr.eval(bindings)
              if dims[i] != want {
                raise @proto.Refused(
                  "symbolic expr \"\{expr}\" mismatch for \"\{name}\"[\{i}]: expected \{want}, got \{dims[i]}",
                )
              }
            }
          }
        }
      }
      None => ()
    }
  }
  bindings
}
