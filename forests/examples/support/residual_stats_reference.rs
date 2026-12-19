//! Frozen pre-Issue-#188 `residuals::stats_for`: every finite |residual| is
//! sorted, then quantiles, tail counts, the top-1 % SSE share and the top
//! records are read off the sorted vector. Kept verbatim as the differential
//! oracle for the unit tests and `residual_stats_bench`. It must not be edited
//! to track live code.

use super::{ResidualStats, TOP_TAIL_RECORDS};

/// The pre-#188 per-output statistics.
pub fn stats_for(residual: &[f32], correction: &[f32], outputs: usize, j: usize) -> ResidualStats {
    let vals: Vec<f32> = residual.iter().skip(j).step_by(outputs).copied().collect();
    let cors: Vec<f32> = correction
        .iter()
        .skip(j)
        .step_by(outputs)
        .copied()
        .collect();
    let mut st = ResidualStats {
        count: vals.len() as u64,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        ..Default::default()
    };
    if vals.is_empty() {
        st.min = 0.0;
        st.max = 0.0;
        return st;
    }
    let mut sum = 0.0;
    let mut sse = 0.0;
    let mut mae = 0.0;
    let mut csse = 0.0;
    for (&v, &c) in vals.iter().zip(&cors) {
        if !v.is_finite() {
            st.non_finite += 1;
            continue;
        }
        let v = f64::from(v);
        sum += v;
        sse += v * v;
        mae += v.abs();
        csse += f64::from(c) * f64::from(c);
        st.min = st.min.min(v);
        st.max = st.max.max(v);
    }
    let n = (vals.len() as u64 - st.non_finite).max(1) as f64;
    st.mean = sum / n;
    st.variance = (sse / n - st.mean * st.mean).max(0.0);
    st.mae = mae / n;
    st.sse = sse;
    st.mse = sse / n;
    st.correction_mse = csse / n;
    let sigma = st.variance.sqrt();
    let mut abs: Vec<(f32, u64)> = vals
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, v)| (v.abs(), i as u64))
        .collect();
    abs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let q = |p: f64| -> f64 {
        if abs.is_empty() {
            return 0.0;
        }
        let k = ((1.0 - p) * (abs.len() - 1) as f64).round() as usize;
        f64::from(abs[k.min(abs.len() - 1)].0)
    };
    st.abs_quantiles = [q(0.5), q(0.9), q(0.99), q(0.999)];
    st.tail_counts = [
        abs.iter()
            .filter(|(a, _)| f64::from(*a) > 2.0 * sigma)
            .count() as u64,
        abs.iter()
            .filter(|(a, _)| f64::from(*a) > 3.0 * sigma)
            .count() as u64,
    ];
    let top1 = (abs.len() / 100).max(1);
    let top_sse: f64 = abs
        .iter()
        .take(top1)
        .map(|(a, _)| f64::from(*a) * f64::from(*a))
        .sum();
    st.top_percent_sse_share = if sse > 0.0 { top_sse / sse } else { 0.0 };
    st.top_records = abs
        .iter()
        .take(TOP_TAIL_RECORDS)
        .map(|&(_, i)| (i, vals[i as usize]))
        .collect();
    st
}
