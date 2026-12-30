// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A refusal carrying a human-readable reason: malformed wire bytes, an unsupported operator, or a model that fails verification.
#derive(@debug.Debug)
pub(all) suberror Refused {
  Refused(String)
}

///|
pub impl Show for Refused with fn output(self, logger) {
  match self {
    Refused(msg) => logger.write_string(msg)
  }
}

///|
pub impl @moonward.ErrorClassified for Refused with fn error_class(_self) {
  @moonward.Refused
}

///|
/// A configured limit was exceeded while reading or lowering.
/// Carries the `limit`, the observed `got` value and `what` was being measured.
#derive(@debug.Debug)
pub(all) suberror Exceeded {
  Exceeded(limit~ : Int32, got~ : Int32, what~ : String)
}

///|
pub impl Show for Exceeded with fn output(self, logger) {
  match self {
    Exceeded(limit~, got~, what~) =>
      logger.write_string("\{what} exceeded limit \{limit} (got \{got})")
  }
}

///|
pub impl @moonward.ErrorClassified for Exceeded with fn error_class(_self) {
  @moonward.Exceeded
}

///|
/// Structural corruption in the input, such as a truncated message or an invalid field encoding.
#derive(@debug.Debug)
pub(all) suberror Broken {
  Broken(String)
}

///|
pub impl Show for Broken with fn output(self, logger) {
  match self {
    Broken(msg) => logger.write_string(msg)
  }
}

///|
pub impl @moonward.ErrorClassified for Broken with fn error_class(_self) {
  @moonward.Broken
}
