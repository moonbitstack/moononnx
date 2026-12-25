// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Safe >2 GiB external tensor data descriptor and path-traversal jail.

///|
/// Reference to an ONNX tensor payload stored in an external file
/// (`TensorProto.external_data` keys `location`, `offset`, `length`).
#derive(Eq, @debug.Debug)
pub(all) struct ExternalData {
  location : String
  offset : Int64
  length : Int64
}

///|
/// Validates an external tensor location against path traversal attacks
/// (`..`, absolute POSIX/Windows paths, drive letters, null bytes, reserved
/// Windows device names) by delegating to `moonglob.jail_resolve`.
pub fn validate_external_location(location : String) -> Unit raise Refused {
  if location == "" {
    raise Refused("external_data location must not be empty")
  }
  let _ = @moonglob.jail_resolve(
    ".",
    location,
    flavor=@moonglob.Flavor::Windows,
  ) catch {
    e => raise Refused("external_data location rejected: \{e}")
  }
}

///|
/// Safely resolves `location` inside `root` using `moonglob.jail_resolve`,
/// rejecting empty paths, absolute overrides, null bytes, and escapes.
pub fn resolve_external_location(
  root : StringView,
  location : String,
  flavor~ : @moonglob.Flavor = @moonglob.Flavor::Posix,
) -> String raise Refused {
  validate_external_location(location)
  @moonglob.jail_resolve(root, location, flavor~) catch {
    e => raise Refused("external_data path rejected: \{e}")
  }
}

///|
/// Validates that `[offset, offset + length)` is non-negative and fits inside
/// `file_length` without 64-bit overflow.
pub fn validate_external_range(
  offset : Int64,
  length : Int64,
  file_length : Int64,
) -> Unit raise Refused {
  if offset < 0L || length < 0L {
    raise Refused(
      "external_data offset/length must be non-negative: offset=\{offset} length=\{length}",
    )
  }
  if offset > file_length || length > file_length - offset {
    raise Refused(
      "external_data range [\{offset}, +\{length}) exceeds file length \{file_length}",
    )
  }
}

///|
/// Open seam for lazily resolving external tensor files without hard-coding OS
/// filesystem access.
pub(open) trait ExternalResolver {
  fn open(Self, location : String) -> &@slice.ByteSource raise Refused
}

///|
/// Reads an external tensor payload safely through `resolver`, enforcing path
/// jail and 64-bit bounds checks.
pub fn read_external_bytes(
  ref_data : ExternalData,
  resolver : &ExternalResolver,
) -> Bytes raise Refused {
  validate_external_location(ref_data.location)
  let source = resolver.open(ref_data.location)
  let total = source.length()
  validate_external_range(ref_data.offset, ref_data.length, total)
  if ref_data.length > 2147483647L {
    raise Refused(
      "external_data slice length \{ref_data.length} exceeds single Bytes buffer limit",
    )
  }
  let n = ref_data.length.to_int()
  let buf = FixedArray::make(n, b'\x00')
  let mut got = 0
  while got < n {
    let view = @slice.MutByteSlice::of(buf).sub(got, end=n) catch {
      e => raise Refused(Show::to_string(e))
    }
    let read = source.read_at(ref_data.offset + got.to_int64(), view) catch {
      e => raise Refused(Show::to_string(e))
    }
    if read <= 0 {
      raise Refused(
        "unexpected EOF reading external_data \"\{ref_data.location}\"",
      )
    }
    got = got + read
  }
  Bytes::from_array(buf)
}
