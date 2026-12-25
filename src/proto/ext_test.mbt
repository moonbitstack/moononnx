// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "external_data location jail rejects traversal and absolute paths" {
  @proto.validate_external_location("weights/model.bin")
  let bad = [
    "", "../secret.bin", "weights/../../etc/passwd", "/abs/path.bin", "\\windows\\sys.bin",
    "C:\\data\\w.bin", "ok/bad\u0000.bin",
  ]
  for path in bad {
    let mut rejected = false
    @proto.validate_external_location(path) catch {
      _ => rejected = true
    }
    assert_true(rejected)
  }
  @proto.validate_external_range(16L, 32L, 64L)
  let mut overflow_rej = false
  @proto.validate_external_range(
    9223372036854775800L, 100L, 9223372036854775807L,
  ) catch {
    _ => overflow_rej = true
  }
  assert_true(overflow_rej)
  assert_eq(
    @proto.resolve_external_location("/models/bert", "weights/layer0.bin"),
    "/models/bert/weights/layer0.bin",
  )
  let mut escape_rej = false
  let _ = @proto.resolve_external_location("/models/bert", "../secret.bin") catch {
    _ => {
      escape_rej = true
      ""
    }
  }
  assert_true(escape_rej)
  let mut reserved_rej = false
  @proto.validate_external_location("weights/CON.bin") catch {
    _ => reserved_rej = true
  }
  assert_true(reserved_rej)
}
