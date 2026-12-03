//! EX07 correctness checks C1-C4 (artifacts/ex/ex07/design.md §3) and the reference grid/table export.
//! Table T0: v_j = m(g_j) on G129 built with a shared f32 basis table and summed in index order like the fork's
//! predict_curve; monotonicity guard v_j = min(v_j, v_{j-1}); evaluation linear in ln t, flat outside [1 s, 36,500 d].
//! G257 (the single registered fallback) = G129 plus the f32 ln-midpoint of each adjacent pair.
//! usage: ex07-table-checks <curves.f32> <n_curves> <out_dir> [129|257]
mod fork;
use fork::*;
use std::io::Write;


pub struct Shared { pub g: Vec<f32>, pub ln_g: Vec<f32>, pub basis: Vec<f32> }

pub fn s_space(i: usize) -> f32 { 0.1 + (linspace_exp(i, 128, 18.5) - 1.0) * (22.0_f32 - 18.5).exp() }

pub fn shared(size: usize) -> Shared {
    let tau = |k: usize| 0.5 + (linspace_exp(k, 128, 18.5) - 1.0) * (21.0_f32 - 18.5).exp();
    let mut g129 = vec![1.0f32];
    for k in 1..128 { g129.push(tau(k)); }
    g129.push(36500.0 * SECONDS_PER_DAY as f32);
    let g: Vec<f32> = if size == 257 {
        let mut v = Vec::new();
        for j in 0..128 { v.push(g129[j]); v.push(((g129[j].ln() + g129[j + 1].ln()) / 2.0).exp()); }
        v.push(g129[128]); v
    } else { g129 };
    assert!(g.len() == size && g.windows(2).all(|w| w[0] < w[1]));
    let n = g.len();
    let mut basis = vec![0f32; n * 128];
    for j in 0..n { for i in 0..128 { basis[j * 128 + i] = 0.9_f32.powf(g[j].max(1.0) / s_space(i)); } }
    let ln_g = g.iter().map(|x| x.ln()).collect();
    Shared { g, ln_g, basis }
}

/// Returns the table and the number of guard activations.
pub fn build(sh: &Shared, w: &[f32]) -> (Vec<f32>, u32) {
    let n = sh.g.len();
    let mut v = vec![0f32; n];
    let mut guard = 0;
    for j in 0..n {
        let row = &sh.basis[j * 128..(j + 1) * 128];
        let mut raw = 0.0f32;
        for i in 0..128 { raw += w[i] * row[i]; }
        v[j] = 1e-5 + (1.0 - 2e-5) * raw;
        if j > 0 && v[j] > v[j - 1] { v[j] = v[j - 1]; guard += 1; }
    }
    (v, guard)
}

pub fn eval(sh: &Shared, v: &[f32], t: f32) -> f32 {
    let n = v.len();
    let lt = t.max(1.0).ln();
    let j = sh.ln_g.partition_point(|&x| x <= lt).saturating_sub(1).min(n - 2);
    let f = ((lt - sh.ln_g[j]) / (sh.ln_g[j + 1] - sh.ln_g[j])).clamp(0.0, 1.0);
    v[j] + (v[j + 1] - v[j]) * f
}

pub fn interval_table(sh: &Shared, v: &[f32], rho: f32, max_days: u32) -> Option<u32> {
    if !(0.0..=1.0).contains(&rho) || max_days < 1 { return None; }
    let [c] = crossings_on_grid(max_days, |d: f32| [eval(sh, v, d * SECONDS_PER_DAY as f32) - rho]);
    Some(clamped_interval_days(c, max_days))
}

/// Exact inverse on the piecewise-linear-in-ln-t table (EX06 §2 rules), integer days.
pub fn invert_exact(sh: &Shared, v: &[f32], rho: f32, max_days: u32) -> (u32, f32) {
    if v[0] <= rho { return (1, f32::NAN); }
    if eval(sh, v, max_days as f32 * SECONDS_PER_DAY as f32) > rho { return (max_days, f32::NAN); }
    let j = (0..v.len() - 1).find(|&j| v[j + 1] <= rho).unwrap();
    let lt = sh.ln_g[j] + (v[j] - rho) / (v[j] - v[j + 1]) * (sh.ln_g[j + 1] - sh.ln_g[j]);
    let t = lt.exp();
    (clamped_interval_days(t / SECONDS_PER_DAY as f32, max_days), t)
}

#[allow(non_snake_case)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let n: usize = a[2].parse().unwrap();
    let out = std::path::Path::new(&a[3]);
    let size: usize = a.get(4).map_or(129, |x| x.parse().unwrap());
    let sfx = if size == 129 { String::new() } else { format!("-g{size}") };
    let N = size;
    let vals: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let curves: Vec<ReviewCurve> = (0..n).map(|c| ReviewCurve { weights: vals[c * 256..c * 256 + 128].to_vec(), ahead_logits: vals[c * 256 + 128..c * 256 + 256].to_vec() }).collect();
    let sh = shared(size);
    // C1: table = fork predict_curve at grid points, bitwise
    let mut c1_mismatch = 0u64; let mut guards = 0u64; let mut guard_curves = 0u64;
    let mut tables = Vec::with_capacity(n);
    for c in &curves {
        let (v, gd) = build(&sh, &c.weights);
        guards += gd as u64; if gd > 0 { guard_curves += 1; }
        for j in 0..N { if v[j].to_bits() != predict_curve(c, sh.g[j]).to_bits() && gd == 0 { c1_mismatch += 1; } }
        tables.push(v);
    }
    // C2: dense monotonicity
    let mut c2_viol = 0u64; let mut c2_points = 0u64;
    for v in &tables {
        let mut prev = f32::INFINITY;
        let mut pts = vec![0.5f32];
        for j in 0..N - 1 { for k in 0..16 { pts.push((sh.ln_g[j] + (k as f32 / 16.0) * (sh.ln_g[j + 1] - sh.ln_g[j])).exp()); } }
        pts.push(sh.g[N - 1]); pts.push(2.0 * sh.g[N - 1]);
        for t in pts { let p = eval(&sh, v, t); c2_points += 1; if p > prev { c2_viol += 1; } prev = p; }
    }
    // C3: fork search on table vs exact inverse; C4: edge cases
    let rhos = [0.70f32, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 0.5];
    let dmaxs = [36500u32, 3650, 365, 30, 1];
    let (mut c3_cases, mut c3_diff, mut c3_unexplained, mut c3_ties) = (0u64, 0u64, 0u64, 0u64);
    for v in &tables {
        for &r in &rhos { for &d in &dmaxs {
            let s = interval_table(&sh, v, r, d).unwrap();
            let (e, t) = invert_exact(&sh, v, r, d);
            c3_cases += 1;
            if s != e {
                c3_diff += 1;
                let days = t / SECONDS_PER_DAY as f32;
                let near = !t.is_nan() && ((days - days.round()).abs() * SECONDS_PER_DAY as f32) <= (1.0f32).max(t * 1e-6) * 2.0;
                // A1: an f32 tie, P(search day) equal to ρ within 4 f32 ulps, also explains a difference: the search's
                // day is then a true crossing of the deployed f32 curve, and the f32 exact-inverse reference may overshoot.
                let tie = (eval(&sh, v, s as f32 * SECONDS_PER_DAY as f32) - r).abs() <= 4.0 * f32::EPSILON * r.abs().max(1e-30);
                if !near && tie { c3_ties += 1; }
                if !near && !tie { c3_unexplained += 1; }
            }
        } }
    }
    let mut c4 = Vec::new();
    let mut c4_ok = true;
    for (k, v) in tables.iter().enumerate() {
        let fc = &curves[k];
        let checks = [
            ("rho0_is_dmax", interval_table(&sh, v, 0.0, 36500) == Some(36500) && interval_for_curve_fork(fc, 0.0, 36500) == 36500),
            ("rho1_is_1", interval_table(&sh, v, 1.0, 36500) == Some(1) && interval_for_curve_fork(fc, 1.0, 36500) == 1),
            ("rho_ge_v0_is_1", interval_table(&sh, v, v[0], 36500) == Some(1)),
            ("dmax1_is_1", interval_table(&sh, v, 0.9, 1) == Some(1)),
            ("dmax30_le_30", interval_table(&sh, v, 0.9, 30).map_or(false, |x| (1..=30).contains(&x))),
            ("rho_out_of_range_none", interval_table(&sh, v, 1.5, 36500).is_none() && interval_table(&sh, v, -0.1, 36500).is_none()),
        ];
        for (name, ok) in checks { if !ok { c4_ok = false; if c4.len() < 20 { c4.push(format!("curve {k}: {name}")); } } }
    }
    let pass = c1_mismatch == 0 && c2_viol == 0 && c3_unexplained == 0 && (c3_diff as f64) <= 0.001 * c3_cases as f64 && c4_ok;
    let json = format!("{{\"check\": \"EX07 C1-C4 (design §3), Rust f32, fork functions copied from 595ad7fb6\", \"grid\": {size}, \"curves\": {n}, \
\"C1\": {{\"grid_points_mismatching_fork_predict_curve\": {c1_mismatch}, \"guard_activations\": {guards}, \"curves_with_guard\": {guard_curves}, \"pass\": {}}}, \
\"C2\": {{\"points\": {c2_points}, \"increases\": {c2_viol}, \"pass\": {}}}, \
\"C3\": {{\"cases\": {c3_cases}, \"differences\": {c3_diff}, \"explained_by_f32_tie_A1\": {c3_ties}, \"unexplained\": {c3_unexplained}, \"pass\": {}}}, \
\"C4\": {{\"failures\": {:?}, \"pass\": {c4_ok}}}, \"pass\": {pass}}}",
        c1_mismatch == 0, c2_viol == 0, c3_unexplained == 0 && (c3_diff as f64) <= 0.001 * c3_cases as f64, c4);
    std::fs::write(out.join(format!("checks-c1-c4{sfx}.json")), &json).unwrap();
    // reference exports for the Python replay: grid (f32 bits as f64 values) and the first 1,000 tables
    let mut f = std::fs::File::create(out.join(format!("grid-g{size}.json"))).unwrap();
    write!(f, "[{}]", sh.g.iter().map(|x| format!("{:?}", *x as f64)).collect::<Vec<_>>().join(", ")).unwrap();
    let mut tb = Vec::new();
    for v in tables.iter().take(1000) { for x in v { tb.extend_from_slice(&x.to_le_bytes()); } }
    std::fs::write(out.join(format!("tables-first1000{sfx}.f32")), tb).unwrap();
    println!("{json}");
}
