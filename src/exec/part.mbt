// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Contiguous acyclic segment of graph nodes assigned to one `ExecutionProvider`.
pub struct SubGraphPartition {
  provider_index : Int32
  provider_name : String
  start_node : Int32
  end_node : Int32
}

///|
/// Partitions a graph's nodes across `providers` in priority order, returning
/// contiguous non-overlapping segments covering `[0, nodes.length())`.
pub fn partition_graph(
  graph : @proto.GraphProto,
  providers : Array[&ExecutionProvider],
) -> Array[SubGraphPartition] raise @proto.Refused {
  if providers.is_empty() {
    raise @proto.Refused(
      "partition_graph requires at least one ExecutionProvider",
    )
  }
  let parts : Array[SubGraphPartition] = []
  let mut i = 0
  while i < graph.node.length() {
    let n = graph.node[i]
    let mut chosen = -1
    for p_idx, prov in providers {
      if prov.supports(n.op_type, n.domain) {
        chosen = p_idx
        break
      }
    }
    if chosen < 0 {
      raise @proto.Refused(
        "no ExecutionProvider supports op \"\{n.op_type}\" (domain=\"\{n.domain}\")",
      )
    }
    if !parts.is_empty() && parts[parts.length() - 1].provider_index == chosen {
      let last = parts[parts.length() - 1]
      parts[parts.length() - 1] = { ..last, end_node: i + 1, }
    } else {
      parts.push({
        provider_index: chosen,
        provider_name: providers[chosen].name(),
        start_node: i,
        end_node: i + 1,
      })
    }
    i = i + 1
  }
  parts
}
