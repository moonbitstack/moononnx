// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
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
