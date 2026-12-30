// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Activation calibration algorithm for static QDQ quantization.
#derive(Eq, @debug.Debug)
pub(all) enum CalibMethod {
  MinMax
  Entropy
  Percentile(Double)
}

///|
/// Symmetric or asymmetric affine quantization parameters `(scale, zero_point)`.
#derive(Eq, @debug.Debug)
pub(all) struct QuantParams {
  scale : Float
  zero_point : Int32
  qmin : Int32
  qmax : Int32
}

///|
/// Computes affine quantization parameters for a slice of floating-point values.
pub fn compute_qdq_params(
  values : ArrayView[Float],
  symmetric~ : Bool = true,
  method_~ : CalibMethod = MinMax,
) -> QuantParams {
  if values.is_empty() {
    return {
      scale: 1.0F,
      zero_point: 0,
      qmin: if symmetric {
        -127
      } else {
        -128
      },
      qmax: 127,
    }
  }
  let mut vmin = values[0].to_double()
  let mut vmax = values[0].to_double()
  for v in values {
    let d = v.to_double()
    if d < vmin {
      vmin = d
    }
    if d > vmax {
      vmax = d
    }
  }
  match method_ {
    Percentile(p) => {
      let sorted = Array::makei(values.length(), fn(i) {
        values[i].to_double().abs()
      })
      sorted.sort()
      let clamped_p = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p }
      let idx = ((sorted.length() - 1).to_double() * clamped_p).to_int()
      let thresh = sorted[idx]
      vmin = -thresh
      vmax = thresh
    }
    Entropy => {
      let abs_max = if vmin.abs() > vmax.abs() {
        vmin.abs()
      } else {
        vmax.abs()
      }
      if abs_max > 0.0 {
        let bins = 64
        let hist = Array::make(bins, 0.0)
        for v in values {
          let b = (v.to_double().abs() / abs_max * (bins - 1).to_double()).to_int()
          let bi = if b < 0 { 0 } else if b >= bins { bins - 1 } else { b }
          hist[bi] = hist[bi] + 1.0
        }
        let mut best_kl = 1.0e30
        let mut best_thresh = abs_max
        let total = values.length().to_double()
        for t in 16..<=bins {
          let mut tail = 0.0
          for j in t..<bins {
            tail = tail + hist[j]
          }
          let mut kl = 0.0
          for j in 0..<t {
            let p = hist[j] / total
            let q = if j == t - 1 { (hist[j] + tail) / total } else { p }
            if p > 0.0 && q > 0.0 {
              kl = kl + p * @math.ln(p / q)
            }
          }
          if kl < best_kl {
            best_kl = kl
            best_thresh = abs_max * (t.to_double() / bins.to_double())
          }
        }
        vmin = -best_thresh
        vmax = best_thresh
      }
    }
    MinMax => ()
  }
  if symmetric {
    let abs_max = if vmin.abs() > vmax.abs() { vmin.abs() } else { vmax.abs() }
    let scale = if abs_max < 1.0e-12 {
      1.0F
    } else {
      Float::from_double(abs_max / 127.0)
    }
    { scale, zero_point: 0, qmin: -127, qmax: 127, }
  } else {
    let lo = if vmin > 0.0 { 0.0 } else { vmin }
    let hi = if vmax < 0.0 { 0.0 } else { vmax }
    let span = hi - lo
    let scale = if span < 1.0e-12 {
      1.0F
    } else {
      Float::from_double(span / 255.0)
    }
    let zp_f = -128.0 - lo / scale.to_double()
    let zp_i = zp_f.round().to_int()
    let zp = if zp_i < -128 { -128 } else if zp_i > 127 { 127 } else { zp_i }
    { scale, zero_point: zp, qmin: -128, qmax: 127, }
  }
}

///|
/// Accumulates activation observations per tensor name during static calibration.
pub struct CalibrationCollector {
  samples : Map[String, Array[Float]]
  method_ : CalibMethod
  symmetric : Bool
}

///|
/// Creates a new `CalibrationCollector`.
pub fn CalibrationCollector::new(
  method_~ : CalibMethod = MinMax,
  symmetric~ : Bool = true,
) -> CalibrationCollector {
  { samples: Map([]), method_, symmetric, }
}

///|
/// Records a batch of floating-point activation samples for `name`.
pub fn CalibrationCollector::observe(
  self : CalibrationCollector,
  name : String,
  values : ArrayView[Float],
) -> Unit {
  let buf = match self.samples.get(name) {
    Some(arr) => arr
    None => {
      let arr : Array[Float] = []
      self.samples[name] = arr
      arr
    }
  }
  for v in values {
    buf.push(v)
  }
}

///|
/// Finalizes collected activation histograms into per-tensor `QuantParams`.
pub fn CalibrationCollector::finalize(
  self : CalibrationCollector,
) -> Map[String, QuantParams] {
  let out : Map[String, QuantParams] = Map([])
  for entry in self.samples {
    let (name, arr) = entry
    out[name] = compute_qdq_params(
      arr[:],
      symmetric=self.symmetric,
      method_=self.method_,
    )
  }
  out
}
