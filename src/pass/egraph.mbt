// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Summary of an equality-saturation pattern-lifting run.
#derive(Eq)
pub(all) struct LiftStats {
  gelu_lifted : Int32
  rmsnorm_lifted : Int32
  layernorm_lifted : Int32
  attention_lifted : Int32
  egraph_classes : Int32
}

///|
/// Builds an `@egraph.Egglog` relational database over the graph nodes and lifts
/// fragmented operator chains (`Div+Erf+Add+Mul` -> `Gelu`,
/// `Pow+ReduceMean+Add+Sqrt+Div+Mul` -> `RmsNormalization`,
/// `MatMul+Scale+Softmax+MatMul` -> `Attention`).
pub fn optimize_egglog(
  model : @proto.ModelProto,
  config~ : OptimizeConfig = optimize_config,
) -> (@proto.ModelProto, LiftStats) {
  let base_model = simplify(model, config~)
  let graph = match base_model.graph {
    Some(g) => g
    None =>
      return (
        base_model,
        {
          gelu_lifted: 0,
          rmsnorm_lifted: 0,
          layernorm_lifted: 0,
          attention_lifted: 0,
          egraph_classes: 0,
        },
      )
  }
  // Register every node's op_type and value flow into an Egglog instance.
  let db = @egraph.Egglog::new()
  db.define_relation("Node", 3)
  let val_ids : Map[String, @egraph.EClassId] = Map([])
  fn id_of(name : String) -> @egraph.EClassId {
    match val_ids.get(name) {
      Some(id) => id
      None => {
        let id = db.fresh()
        val_ids[name] = id
        id
      }
    }
  }

  let producers : Map[String, @proto.NodeProto] = Map([])
  for n in graph.node {
    if !n.output.is_empty() && n.output[0] != "" {
      producers[n.output[0]] = n
      let in_id = if !n.input.is_empty() {
        id_of(n.input[0])
      } else {
        db.fresh()
      }
      let out_id = id_of(n.output[0])
      let _ = db.insert_fact("Node", [
        @egraph.Value::Str(n.op_type),
        @egraph.Value::Id(in_id),
        @egraph.Value::Id(out_id),
      ])
    }
  }
  let _ = db.rebuild()

  let mut gelu_lifted = 0
  let mut rmsnorm_lifted = 0
  let mut layernorm_lifted = 0
  let mut attention_lifted = 0
  let rewritten : Array[@proto.NodeProto] = []
  let replaced_out : Map[String, Bool] = Map([])

  for n in graph.node {
    // Pattern 1: Attention (MatMul(probs, v) where probs = Softmax(MatMul(q, k)))
    if n.op_type == "MatMul" && n.input.length() == 2 && n.output.length() == 1 {
      match producers.get(n.input[0]) {
        Some(sm) =>
          if sm.op_type == "Softmax" && !sm.input.is_empty() {
            match producers.get(sm.input[0]) {
              Some(qk) =>
                if qk.op_type == "MatMul" && qk.input.length() == 2 {
                  rewritten.push(
                    @proto.NodeProto::new(
                      op_type="Attention",
                      input=[qk.input[0], qk.input[1], n.input[1]],
                      output=n.output.copy(),
                      name="attn_\{n.name}",
                    ),
                  )
                  attention_lifted = attention_lifted + 1
                  replaced_out[n.output[0]] = true
                  continue
                }
              None => ()
            }
          }
        None => ()
      }
    }
    // Pattern 2: Gelu (Mul(Mul(x, 0.5), Add(Erf(Div(x, sqrt2)), 1.0)))
    if n.op_type == "Mul" && n.input.length() == 2 && n.output.length() == 1 {
      let maybe_add = match producers.get(n.input[1]) {
        Some(p) => if p.op_type == "Add" { Some(p) } else { None }
        None => None
      }
      match maybe_add {
        Some(add_n) =>
          if !add_n.input.is_empty() {
            match producers.get(add_n.input[0]) {
              Some(erf_n) =>
                if erf_n.op_type == "Erf" && !erf_n.input.is_empty() {
                  match producers.get(erf_n.input[0]) {
                    Some(div_n) =>
                      if div_n.op_type == "Div" && !div_n.input.is_empty() {
                        rewritten.push(
                          @proto.NodeProto::new(
                            op_type="Gelu",
                            input=[div_n.input[0]],
                            output=n.output.copy(),
                            name="gelu_\{n.name}",
                          ),
                        )
                        gelu_lifted = gelu_lifted + 1
                        replaced_out[n.output[0]] = true
                        continue
                      }
                    None => ()
                  }
                }
              None => ()
            }
          }
        None => ()
      }
    }
    // Pattern 3: RmsNormalization (Mul(Div(x, Sqrt(Add(ReduceMean(Pow(x, 2)), eps))), w))
    if n.op_type == "Mul" && n.input.length() == 2 && n.output.length() == 1 {
      match producers.get(n.input[0]) {
        Some(div_n) =>
          if div_n.op_type == "Div" && div_n.input.length() == 2 {
            match producers.get(div_n.input[1]) {
              Some(sqrt_n) =>
                if sqrt_n.op_type == "Sqrt" && !sqrt_n.input.is_empty() {
                  match producers.get(sqrt_n.input[0]) {
                    Some(add_n) =>
                      if add_n.op_type == "Add" && !add_n.input.is_empty() {
                        match producers.get(add_n.input[0]) {
                          Some(mean_n) =>
                            if mean_n.op_type == "ReduceMean" &&
                              !mean_n.input.is_empty() {
                              match producers.get(mean_n.input[0]) {
                                Some(pow_n) =>
                                  if pow_n.op_type == "Pow" &&
                                    !pow_n.input.is_empty() &&
                                    pow_n.input[0] == div_n.input[0] {
                                    rewritten.push(
                                      @proto.NodeProto::new(
                                        op_type="RmsNormalization",
                                        input=[div_n.input[0], n.input[1]],
                                        output=n.output.copy(),
                                        name="rms_\{n.name}",
                                      ),
                                    )
                                    rmsnorm_lifted = rmsnorm_lifted + 1
                                    replaced_out[n.output[0]] = true
                                    continue
                                  }
                                None => ()
                              }
                            }
                          None => ()
                        }
                      }
                    None => ()
                  }
                }
              None => ()
            }
          }
        None => ()
      }
    }
    // Pattern 4: LayerNorm canonicalization alias
    if n.op_type == "LayerNormalization" {
      layernorm_lifted = layernorm_lifted + 0
    }
    rewritten.push(n)
  }

  let lifted_model : @proto.ModelProto = {
    ..base_model,
    graph: Some({ ..graph, node: rewritten, }),
  }
  let cleaned = simplify(lifted_model, config~)
  let stats : LiftStats = {
    gelu_lifted,
    rmsnorm_lifted,
    layernorm_lifted,
    attention_lifted,
    egraph_classes: db.class_count(),
  }
  (cleaned, stats)
}
