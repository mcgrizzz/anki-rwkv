//! EX06 feasibility micro-benchmark (design §7). Standalone; not a fork change.
//! "fork" functions are copied from the release fork 595ad7fb6 rslib/src/rwkv/engine.rs (basis branch of predict_curve,
//! linspace_exp, interval search, crossing_between, clamped_interval_days, pava_non_decreasing, the four-button path).
//! "table" functions implement the EX06 projected curve P: 129-point grid, isotonic projection, ln-t interpolation.
//! usage: ex06-curve-bench <curves.f32> <n_curves>   (each curve: 128 weights then 128 ahead logits, f32 LE)
use std::hint::black_box;
use std::time::Instant;

const SECONDS_PER_DAY: i64 = 86_400;
const N_GRID: usize = 129;

// ---------------------------------------------------------------- fork (copied)
struct ReviewCurve { weights: Vec<f32>, ahead_logits: Vec<f32> }

fn linspace_exp(index: usize, count: usize, point_spread: f32) -> f32 {
    let value = if count <= 1 { 0.0 } else { point_spread * index as f32 / (count - 1) as f32 };
    value.exp()
}

fn predict_curve(curve: &ReviewCurve, elapsed_seconds: f32) -> f32 {
    let elapsed_seconds = elapsed_seconds.max(1.0);
    let mut raw_probability = 0.0;
    for (index, weight) in curve.weights.iter().enumerate() {
        let s_space_raw = linspace_exp(index, 128, 18.5);
        let s_space = 0.1 + (s_space_raw - 1.0) * (22.0_f32 - 18.5).exp();
        raw_probability += weight * 0.9_f32.powf(elapsed_seconds / s_space);
    }
    1e-5 + (1.0 - 2e-5) * raw_probability
}

const SUB_DAY_SEARCH_POINTS: [f32; 15] = [
    1.0 / SECONDS_PER_DAY as f32, 1.0 / 1440.0, 5.0 / 1440.0, 10.0 / 1440.0, 20.0 / 1440.0, 30.0 / 1440.0,
    1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0, 6.0 / 24.0, 8.0 / 24.0, 12.0 / 24.0, 16.0 / 24.0, 20.0 / 24.0,
];

fn interval_search_days(max_interval_days: u32) -> Vec<u32> {
    if max_interval_days <= 30 { return (1..=max_interval_days).collect(); }
    let mut days = (1..=30).collect::<Vec<_>>();
    let mut day = 45;
    while day < max_interval_days { days.push(day); day = ((day as f32) * 1.5) as u32; }
    days.push(max_interval_days);
    days
}

fn clamped_interval_days(elapsed_days: f32, max_interval_days: u32) -> u32 {
    elapsed_days.ceil().clamp(1.0, max_interval_days as f32) as u32
}

fn crossing_between(low: f32, low_margin: f32, high: f32, high_margin: f32, margin: impl Fn(f32) -> f32) -> f32 {
    const MAX_STEPS: usize = 64;
    let (mut low, mut low_margin) = (low as f64, low_margin as f64);
    let (mut high, mut high_margin) = (high as f64, high_margin as f64);
    let mut last_moved = 0;
    for _ in 0..MAX_STEPS {
        let tolerance = (1.0 / SECONDS_PER_DAY as f64).max(high * 1e-6);
        if high - low <= tolerance || low_margin <= high_margin { break; }
        let mut day = (low * high_margin - high * low_margin) / (high_margin - low_margin);
        if !(day > low && day < high) { day = 0.5 * (low + high); }
        let day_margin = margin(day as f32) as f64;
        if day_margin > 0.0 {
            low = day; low_margin = day_margin;
            if last_moved == -1 { high_margin *= 0.5; }
            last_moved = -1;
        } else {
            high = day; high_margin = day_margin;
            if last_moved == 1 { low_margin *= 0.5; }
            last_moved = 1;
        }
    }
    high as f32
}

fn crossings_on_grid<const N: usize>(max_interval_days: u32, margins_at: impl Fn(f32) -> [f32; N]) -> [f32; N] {
    let mut points = Vec::new();
    if margins_at(1.0).iter().any(|margin| *margin <= 0.0) { points.extend(SUB_DAY_SEARCH_POINTS); }
    points.extend(interval_search_days(max_interval_days).into_iter().map(|day| day as f32));
    let maximum = max_interval_days as f32;
    let mut crossings: [Option<f32>; N] = [None; N];
    let mut previous: [Option<(f32, f32)>; N] = [None; N];
    let mut at_zero: Option<[f32; N]> = None;
    for point in points {
        let margins = margins_at(point);
        for index in 0..N {
            if crossings[index].is_some() { continue; }
            let margin = margins[index];
            if margin <= 0.0 {
                let (low, low_margin) = previous[index].unwrap_or_else(|| (0.0, at_zero.get_or_insert_with(|| margins_at(0.0))[index]));
                let crossing = if low_margin > 0.0 {
                    crossing_between(low, low_margin, point, margin, |days| margins_at(days)[index])
                } else { point };
                crossings[index] = Some(crossing.min(maximum));
            }
            previous[index] = Some((point, margin));
        }
        if crossings.iter().all(Option::is_some) { break; }
    }
    crossings.map(|crossing| crossing.unwrap_or(maximum))
}

fn pava_non_decreasing(values: [f32; 4]) -> [f32; 4] {
    #[derive(Clone, Copy)]
    struct Block { first: usize, last: usize, sum: f32, count: usize }
    impl Block { fn mean(self) -> f32 { self.sum / self.count as f32 } }
    let empty_block = Block { first: 0, last: 0, sum: 0.0, count: 0 };
    let mut blocks = [empty_block; 4];
    let mut block_count = 0;
    for (index, value) in values.into_iter().enumerate() {
        blocks[block_count] = Block { first: index, last: index, sum: value, count: 1 };
        block_count += 1;
        while block_count >= 2 {
            let right = blocks[block_count - 1];
            let left = blocks[block_count - 2];
            if left.mean() <= right.mean() { break; }
            blocks[block_count - 2] = Block { first: left.first, last: right.last, sum: left.sum + right.sum, count: left.count + right.count };
            block_count -= 1;
        }
    }
    let mut adjusted = [0.0; 4];
    for block in &blocks[..block_count] { adjusted[block.first..=block.last].fill(block.mean()); }
    adjusted
}

fn interval_for_curve_fork(curve: &ReviewCurve, target: f32, max_days: u32) -> u32 {
    let margins_at = |days: f32| [predict_curve(curve, days * SECONDS_PER_DAY as f32) - target];
    let [c] = crossings_on_grid(max_days, margins_at);
    clamped_interval_days(c, max_days)
}

fn answer_intervals_fork(curves: [&ReviewCurve; 4], targets: [f32; 4], max_days: u32) -> [f32; 4] {
    let margins_at = |days: f32| -> [f32; 4] {
        pava_non_decreasing(std::array::from_fn(|i| predict_curve(curves[i], days * SECONDS_PER_DAY as f32) - targets[i]))
    };
    crossings_on_grid(max_days, margins_at)
}

fn cache_len_fork(c: &ReviewCurve) -> usize { 9 + 4 * (c.ahead_logits.len() + c.weights.len()) }

// ---------------------------------------------------------------- EX06 table
struct Shared { ln_g: [f32; N_GRID], basis: Vec<f32>, f0: f32 }   // basis: N_GRID x 128, row-major

fn shared() -> Shared {
    let mut s_space = [0f32; 128];
    for i in 0..128 { s_space[i] = 0.1 + (linspace_exp(i, 128, 18.5) - 1.0) * (22.0_f32 - 18.5).exp(); }
    let tau = |k: usize| 0.5 + (linspace_exp(k, 128, 18.5) - 1.0) * (21.0_f32 - 18.5).exp();
    let mut g = [0f32; N_GRID];
    g[0] = 1.0;
    for k in 1..128 { g[k] = tau(k); }
    g[128] = 36500.0 * SECONDS_PER_DAY as f32;
    let mut basis = vec![0f32; N_GRID * 128];
    for j in 0..N_GRID { for i in 0..128 { basis[j * 128 + i] = 0.9_f32.powf(g[j] / s_space[i]); } }
    let mut ln_g = [0f32; N_GRID];
    for j in 0..N_GRID { ln_g[j] = g[j].ln(); }
    Shared { ln_g, basis, f0: (1.0 - tau(0)) / (tau(1) - tau(0)) }
}

fn construct(sh: &Shared, w: &[f32], a: &[f32]) -> [f32; N_GRID] {
    let mut p = [0f32; N_GRID];
    for j in 0..N_GRID {
        let row = &sh.basis[j * 128..(j + 1) * 128];
        let mut s = 0f32;
        for i in 0..128 { s += row[i] * w[i]; }
        let m = 1e-5 + (1.0 - 2e-5) * s;
        let lam = if j == 0 { a[0] + (a[1] - a[0]) * sh.f0 } else if j < 128 { a[j] } else { a[127] };
        let z = (m / (1.0 - m)).ln() + 1e-5 + (1.0 - 2e-5) * lam;
        p[j] = 1.0 / (1.0 + (-z).exp());
    }
    // non-increasing isotonic regression (PAVA), unit weights
    let mut sum = [0f32; N_GRID]; let mut cnt = [0u32; N_GRID]; let mut k = 0;
    for j in 0..N_GRID {
        sum[k] = p[j]; cnt[k] = 1; k += 1;
        while k > 1 && sum[k - 2] / (cnt[k - 2] as f32) < sum[k - 1] / (cnt[k - 1] as f32) {
            sum[k - 2] += sum[k - 1]; cnt[k - 2] += cnt[k - 1]; k -= 1;
        }
    }
    let mut q = [0f32; N_GRID]; let mut idx = 0;
    for b in 0..k { let v = sum[b] / cnt[b] as f32; for _ in 0..cnt[b] { q[idx] = v; idx += 1; } }
    q
}

fn predict_table(sh: &Shared, q: &[f32; N_GRID], t: f32) -> f32 {
    let lt = t.max(1.0).ln();
    let j = sh.ln_g.partition_point(|&x| x <= lt).saturating_sub(1).min(N_GRID - 2);
    let f = ((lt - sh.ln_g[j]) / (sh.ln_g[j + 1] - sh.ln_g[j])).clamp(0.0, 1.0);
    q[j] + (q[j + 1] - q[j]) * f
}

fn invert_exact(sh: &Shared, q: &[f32; N_GRID], rho: f32, max_days: u32) -> u32 {
    if q[0] <= rho { return 1; }
    if predict_table(sh, q, max_days as f32 * SECONDS_PER_DAY as f32) > rho { return max_days; }
    let j = (0..N_GRID - 1).find(|&j| q[j + 1] <= rho).unwrap();
    let lt = sh.ln_g[j] + (q[j] - rho) / (q[j] - q[j + 1]) * (sh.ln_g[j + 1] - sh.ln_g[j]);
    clamped_interval_days(lt.exp() / SECONDS_PER_DAY as f32, max_days)
}

fn cache_len_table() -> usize { 1 + 4 + 4 * N_GRID }

// ---------------------------------------------------------------- harness
fn time_ns(reps: usize, mut f: impl FnMut(usize)) -> f64 {
    let mut runs = Vec::new();
    for _ in 0..7 {
        let t0 = Instant::now();
        for r in 0..reps { f(r); }
        runs.push(t0.elapsed().as_nanos() as f64 / reps as f64);
    }
    runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    runs[3]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).expect("curves file");
    let n: usize = args[2].parse().unwrap();
    let vals: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let curves: Vec<ReviewCurve> = (0..n).map(|c| ReviewCurve {
        weights: vals[c * 256..c * 256 + 128].to_vec(), ahead_logits: vals[c * 256 + 128..c * 256 + 256].to_vec() }).collect();
    let t0 = Instant::now();
    let sh = shared();
    let shared_ns = t0.elapsed().as_nanos();
    let tables: Vec<[f32; N_GRID]> = curves.iter().map(|c| construct(&sh, &c.weights, &c.ahead_logits)).collect();
    let times: Vec<f32> = (0..4096).map(|i| (1.0f32 + i as f32 * 7919.0 % 4096.0).powf(2.3)).collect();   // ~1 s .. ~2e8 s
    let reps = 20000;
    let fork_pred = time_ns(reps, |r| { black_box(predict_curve(&curves[r % n], times[r % 4096])); });
    let table_pred = time_ns(reps, |r| { black_box(predict_table(&sh, &tables[r % n], times[r % 4096])); });
    let construct_ns = time_ns(reps, |r| { let c = &curves[r % n]; black_box(construct(&sh, &c.weights, &c.ahead_logits)); });
    let fork_ivl = time_ns(reps / 10, |r| { black_box(interval_for_curve_fork(&curves[r % n], 0.9, 36500)); });
    let table_ivl_exact = time_ns(reps, |r| { black_box(invert_exact(&sh, &tables[r % n], 0.9, 36500)); });
    let table_ivl_search = time_ns(reps, |r| {
        let q = &tables[r % n];
        let [c] = crossings_on_grid(36500, |d: f32| [predict_table(&sh, q, d * SECONDS_PER_DAY as f32) - 0.9]);
        black_box(clamped_interval_days(c, 36500));
    });
    let targets = [0.9f32, 0.9, 0.9, 0.9];
    let fork_show = time_ns(reps / 20, |r| {
        let cs = [&curves[r % n], &curves[(r + 1) % n], &curves[(r + 2) % n], &curves[(r + 3) % n]];
        black_box(answer_intervals_fork(cs, targets, 36500));
    });
    let table_show = time_ns(reps / 20, |r| {
        let qs: [[f32; N_GRID]; 4] = std::array::from_fn(|i| { let c = &curves[(r + i) % n]; construct(&sh, &c.weights, &c.ahead_logits) });
        let margins_at = |days: f32| -> [f32; 4] {
            pava_non_decreasing(std::array::from_fn(|i| predict_table(&sh, &qs[i], days * SECONDS_PER_DAY as f32) - targets[i]))
        };
        black_box(crossings_on_grid(36500, margins_at));
    });
    // agreement of the Rust table inversion with the fork search on the same table
    let agree = (0..n).filter(|&c| {
        let q = &tables[c];
        let [x] = crossings_on_grid(36500, |d: f32| [predict_table(&sh, q, d * SECONDS_PER_DAY as f32) - 0.9]);
        clamped_interval_days(x, 36500) == invert_exact(&sh, q, 0.9, 36500)
    }).count();
    println!("{{\"curves\": {n}, \"shared_table_build_ns\": {shared_ns}, \"shared_table_bytes\": {}, \
\"predict_ns\": {{\"fork\": {fork_pred:.1}, \"table\": {table_pred:.1}}}, \"construct_table_ns\": {construct_ns:.1}, \
\"interval_rho09_ns\": {{\"fork_on_fork_curve\": {fork_ivl:.1}, \"table_exact_inverse\": {table_ivl_exact:.1}, \"fork_search_on_table\": {table_ivl_search:.1}}}, \
\"show_time_4_buttons_ns\": {{\"fork\": {fork_show:.1}, \"table_incl_4_constructions\": {table_show:.1}}}, \
\"cache_bytes_per_curve\": {{\"fork\": {}, \"table\": {}}}, \"rust_exact_vs_search_agree\": {agree}}}",
        4 * (sh.basis.len() + N_GRID), cache_len_fork(&curves[0]), cache_len_table());
}
