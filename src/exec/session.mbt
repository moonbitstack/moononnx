// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for `InferenceSession` merged via `@moonknob.Merge`.
#derive(Eq)
pub(all) struct SessionConfig {
  optimize : Bool
  verify : Bool
  arena : Bool
}

///|
/// Default inference session settings.
pub let session_config : SessionConfig = {
  optimize: true,
  verify: true,
  arena: true,
}

///|
/// Resolves `SessionConfig` using `@moonknob.Merge` precedence.
pub fn SessionConfig::resolve(
  config? : SessionConfig,
  optimize? : Bool,
  verify? : Bool,
  arena? : Bool,
  wins~ : @moonknob.Wins = @moonknob.Extra,
) -> SessionConfig {
  let m = @moonknob.Merge::new(wins)
  let base = match config {
    Some(c) => c
    None => session_config
  }
  {
    optimize: m.pick("optimize", base.optimize, optimize),
    verify: m.pick("verify", base.verify, verify),
    arena: m.pick("arena", base.arena, arena),
  }
}

///|
/// Named input/output tensor binding container for `InferenceSession`.
pub struct IoBinding {
  inputs : Map[String, @tensor.Tensor]
  outputs : Map[String, @tensor.Tensor]
}

///|
/// Creates an empty `IoBinding`.
pub fn IoBinding::new() -> IoBinding {
  { inputs: Map([]), outputs: Map([]), }
}

///|
/// Binds an input tensor by graph input name.
pub fn IoBinding::bind_input(
  self : IoBinding,
  name : String,
  tensor : @tensor.Tensor,
) -> Unit {
  self.inputs[name] = tensor
}

///|
/// Reads a bound output tensor by graph output name.
#alias("_[_]")
pub fn IoBinding::get_output(
  self : IoBinding,
  name : String,
) -> @tensor.Tensor? {
  self.outputs.get(name)
}

///|
/// High-level multi-provider ONNX inference session.
pub struct InferenceSession {
  model : @proto.ModelProto
  providers : Array[&ExecutionProvider]
  partitions : Array[SubGraphPartition]
  config : SessionConfig
  custom : Array[&@lower.OpLowerer]
}

///|
/// Builds an `InferenceSession` from a `ModelProto`, optionally verifying,
/// simplifying, and partitioning across `providers`.
pub fn InferenceSession::from_model(
  model : @proto.ModelProto,
  providers? : Array[&ExecutionProvider],
  config~ : SessionConfig = session_config,
  custom~ : Array[&@lower.OpLowerer] = [],
) -> InferenceSession raise @proto.Refused {
  let provs : Array[&ExecutionProvider] = match providers {
    Some(ps) => ps
    None => [GgmlProvider::cpu_simd()]
  }
  let prepared = if config.optimize { @pass.simplify(model) } else { model }
  if config.verify {
    let _ = @verify.verify_model(prepared)
  }
  let graph = match prepared.graph {
    Some(g) => g
    None => raise @proto.Refused("ModelProto has no graph")
  }
  let partitions = partition_graph(graph, provs)
  { model: prepared, providers: provs, partitions, config, custom, }
}

///|
/// Returns the provider partitions computed for this session's graph.
pub fn InferenceSession::partitions(
  self : InferenceSession,
) -> Array[SubGraphPartition] {
  self.partitions
}

///|
/// Runs inference on the provided named input tensors and returns named output tensors.
pub fn InferenceSession::run(
  self : InferenceSession,
  inputs : Map[String, @tensor.Tensor],
) -> Map[String, @tensor.Tensor] raise @proto.Refused {
  let lowered = @lower.to_ggml(
    self.model,
    runtime_inputs=inputs,
    custom=self.custom,
  )
  let backends : Array[&@backend.Backend] = Array::makei(
    self.providers.length(),
    fn(i) { self.providers[i].backend() },
  )
  let sched = if self.config.arena {
    @sched.Sched::arena(backends~) catch {
      e => raise @proto.Refused("scheduler error: \{Show::to_string(e)}")
    }
  } else {
    @sched.Sched::fresh(backends~) catch {
      e => raise @proto.Refused("scheduler error: \{Show::to_string(e)}")
    }
  }
  sched.compute(graph=lowered.graph) catch {
    e => raise @proto.Refused("compute error: \{Show::to_string(e)}")
  }
  let out : Map[String, @tensor.Tensor] = Map([])
  for entry in lowered.outputs {
    let (name, t) = entry
    let raw = sched.read_back(t) catch {
      e => raise @proto.Refused("read_back error: \{Show::to_string(e)}")
    }
    let copied = @tensor.Tensor::of_bytes(
      dtype=t.dtype(),
      ne=t.ne(),
      bytes=raw,
      name=t.name(),
    ) catch {
      e => raise @proto.Refused("output tensor error: \{Show::to_string(e)}")
    }
    out[name] = copied
  }
  out
}

///|
/// Executes inference using an `IoBinding` container, populating `binding.outputs`.
pub fn InferenceSession::run_bound(
  self : InferenceSession,
  binding : IoBinding,
) -> Unit raise @proto.Refused {
  let res = self.run(binding.inputs)
  for entry in res {
    let (k, v) = entry
    binding.outputs[k] = v
  }
}
