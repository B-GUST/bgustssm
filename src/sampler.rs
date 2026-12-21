//! Deterministic token sampling (greedy argmax, temperature, top-p nucleus).

use anyhow::{ensure, Result};

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.9,
        }
    }
}

/// Minimal deterministic PRNG (SplitMix64) so sampling needs zero external RNG deps.
#[derive(Debug, Clone)]
pub struct Sampler {
    state: u64,
    params: SamplingParams,
    probs_buf: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new(seed: u64, params: SamplingParams) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            params,
            probs_buf: Vec::new(),
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // 24 bits of mantissa precision in [0.0, 1.0)
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Sample the next token id from `logits`.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        ensure!(!logits.is_empty(), "cannot sample from empty logits");
        if self.params.temperature <= 0.0 {
            return Ok(argmax(logits) as u32);
        }

        let inv_temp = 1.0 / self.params.temperature;
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        ensure!(max_logit.is_finite(), "all logits are non-finite");

        self.probs_buf.clear();
        let mut sum = 0.0f32;
        for (idx, &v) in logits.iter().enumerate() {
            let p = if v.is_finite() {
                ((v - max_logit) * inv_temp).exp()
            } else {
                0.0
            };
            sum += p;
            self.probs_buf.push((idx, p));
        }

        if sum <= 0.0 || !sum.is_finite() {
            return Ok(argmax(logits) as u32);
        }
        for (_, p) in &mut self.probs_buf {
            *p /= sum;
        }

        // Top-p nucleus truncation
        let top_p = self.params.top_p.clamp(0.01, 1.0);
        self.probs_buf
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut cutoff_len = self.probs_buf.len();
        let mut cum = 0.0f32;
        for (i, &(_, p)) in self.probs_buf.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff_len = i + 1;
                break;
            }
        }
        let nucleus_sum: f32 = self.probs_buf[..cutoff_len].iter().map(|&(_, p)| p).sum();
        let r = self.next_f32() * nucleus_sum;
        let mut acc = 0.0f32;
        for &(idx, p) in &self.probs_buf[..cutoff_len] {
            acc += p;
            if acc >= r {
                return Ok(idx as u32);
            }
        }
        Ok(self.probs_buf[0].0 as u32)
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_sampling_picks_exact_argmax() {
        let mut sampler = Sampler::new(42, SamplingParams::default());
        let logits = [-1.0, 0.25, 3.75, 3.5, f32::NAN];
        assert_eq!(sampler.sample(&logits).unwrap(), 2);
    }

    #[test]
    fn temperature_and_top_p_sampling_is_deterministic_and_bounded() {
        let logits = [-10.0, 5.0, 4.8, -10.0, -10.0];
        let mut s1 = Sampler::new(
            123,
            SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
            },
        );
        let mut s2 = Sampler::new(
            123,
            SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
            },
        );
        for _ in 0..20 {
            let t1 = s1.sample(&logits).unwrap();
            let t2 = s2.sample(&logits).unwrap();
            assert_eq!(t1, t2);
            assert!(t1 == 1 || t1 == 2, "top-p should stay within dominant tokens");
        }
    }

    #[test]
    fn rejects_empty_logits() {
        let mut sampler = Sampler::new(1, SamplingParams::default());
        assert!(sampler.sample(&[]).is_err());
    }
}
