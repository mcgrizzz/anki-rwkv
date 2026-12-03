//! EX07 correctness checks C1-C4 (design §3). Standalone; not a fork change.
//! "fork" functions are copied from the release fork 595ad7fb6 rslib/src/rwkv/engine.rs (basis branch of predict_curve,
//! linspace_exp, interval search, crossing_between, clamped_interval_days, pava_non_decreasing, the four-button path).
#![allow(dead_code)]

pub const SECONDS_PER_DAY: i64 = 86_400;

// ---------------------------------------------------------------- fork (copied)
pub struct ReviewCurve { pub weights: Vec<f32>, pub ahead_logits: Vec<f32> }

pub fn linspace_exp(index: usize, count: usize, point_spread: f32) -> f32 {
    let value = if count <= 1 { 0.0 } else { point_spread * index as f32 / (count - 1) as f32 };
    value.exp()
}

pub fn predict_curve(curve: &ReviewCurve, elapsed_seconds: f32) -> f32 {
    let elapsed_seconds = elapsed_seconds.max(1.0);
    let mut raw_probability = 0.0;
    for (index, weight) in curve.weights.iter().enumerate() {
        let s_space_raw = linspace_exp(index, 128, 18.5);
        let s_space = 0.1 + (s_space_raw - 1.0) * (22.0_f32 - 18.5).exp();
        raw_probability += weight * 0.9_f32.powf(elapsed_seconds / s_space);
    }
    1e-5 + (1.0 - 2e-5) * raw_probability
}

pub const SUB_DAY_SEARCH_POINTS: [f32; 15] = [
    1.0 / SECONDS_PER_DAY as f32, 1.0 / 1440.0, 5.0 / 1440.0, 10.0 / 1440.0, 20.0 / 1440.0, 30.0 / 1440.0,
    1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0, 6.0 / 24.0, 8.0 / 24.0, 12.0 / 24.0, 16.0 / 24.0, 20.0 / 24.0,
];

pub fn interval_search_days(max_interval_days: u32) -> Vec<u32> {
    if max_interval_days <= 30 { return (1..=max_interval_days).collect(); }
    let mut days = (1..=30).collect::<Vec<_>>();
    let mut day = 45;
    while day < max_interval_days { days.push(day); day = ((day as f32) * 1.5) as u32; }
    days.push(max_interval_days);
    days
}

pub fn clamped_interval_days(elapsed_days: f32, max_interval_days: u32) -> u32 {
    elapsed_days.ceil().clamp(1.0, max_interval_days as f32) as u32
}

pub fn crossing_between(low: f32, low_margin: f32, high: f32, high_margin: f32, margin: impl Fn(f32) -> f32) -> f32 {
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

pub fn crossings_on_grid<const N: usize>(max_interval_days: u32, margins_at: impl Fn(f32) -> [f32; N]) -> [f32; N] {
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

pub fn pava_non_decreasing(values: [f32; 4]) -> [f32; 4] {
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

pub fn interval_for_curve_fork(curve: &ReviewCurve, target: f32, max_days: u32) -> u32 {
    let margins_at = |days: f32| [predict_curve(curve, days * SECONDS_PER_DAY as f32) - target];
    let [c] = crossings_on_grid(max_days, margins_at);
    clamped_interval_days(c, max_days)
}

pub fn answer_intervals_fork(curves: [&ReviewCurve; 4], targets: [f32; 4], max_days: u32) -> [f32; 4] {
    let margins_at = |days: f32| -> [f32; 4] {
        pava_non_decreasing(std::array::from_fn(|i| predict_curve(curves[i], days * SECONDS_PER_DAY as f32) - targets[i]))
    };
    crossings_on_grid(max_days, margins_at)
}

pub fn cache_len_fork(c: &ReviewCurve) -> usize { 9 + 4 * (c.ahead_logits.len() + c.weights.len()) }

