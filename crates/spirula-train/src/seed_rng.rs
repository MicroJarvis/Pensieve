//! Explicit macOS libc++ seed profile, not a portable promise about C++ STL.
//! MT19937 is standardized; distributions/shuffle are frozen by native goldens.

#[derive(Clone, Debug)]
pub(crate) struct SeedRng {
    state: [u32; 624],
    cursor: usize,
    normal_spare: Option<f32>,
    pub(crate) draws: u64,
}

impl SeedRng {
    pub(crate) fn new() -> Self {
        Self::with_seed(42)
    }

    pub(crate) fn with_seed(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1812433253_u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            cursor: 624,
            normal_spare: None,
            draws: 0,
        }
    }

    pub(crate) fn next(&mut self) -> u32 {
        if self.cursor == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.cursor = 0;
        }
        let mut value = self.state[self.cursor];
        self.cursor += 1;
        self.draws += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680;
        value ^= (value << 15) & 0xefc60000;
        value ^ (value >> 18)
    }

    pub(crate) fn uniform(&mut self) -> f32 {
        self.next() as f32 / 4294967296.0_f32
    }

    pub(crate) fn normal(&mut self) -> f32 {
        if let Some(value) = self.normal_spare.take() {
            return value;
        }
        loop {
            // clang's O3 compiles this uniform multiply/add with contraction.
            let u = self.uniform().mul_add(2.0, -1.0);
            let v = self.uniform().mul_add(2.0, -1.0);
            let s = u.mul_add(u, v * v);
            if s > 1.0 || s == 0.0 {
                continue;
            }
            let factor = (-2.0 * s.ln() / s).sqrt();
            self.normal_spare = Some(v * factor);
            return u * factor;
        }
    }

    #[cfg(test)]
    pub(crate) fn shuffle(&mut self, values: &mut [usize]) {
        self.shuffle_cancellable(values, &spirula_core::CancelToken::new())
            .unwrap();
    }

    pub(crate) fn shuffle_cancellable(
        &mut self,
        values: &mut [usize],
        cancel: &spirula_core::CancelToken,
    ) -> Result<(), spirula_core::DomainError> {
        // libc++ uniform_int<ptrdiff_t>: low-bit independent_bits_engine and
        // rejection sampling. Source counts are bounded to i32 by KNN ABI.
        for i in 0..values.len().saturating_sub(1) {
            if i % 1024 == 0 {
                cancel.check()?;
            }
            let range = (values.len() - i) as u32;
            let bits = 32 - (range - 1).leading_zeros();
            let mask = if bits == 32 {
                u32::MAX
            } else {
                (1u32 << bits) - 1
            };
            let offset = loop {
                let value = self.next() & mask;
                if value < range {
                    break value as usize;
                }
            };
            values.swap(i, i + offset);
        }
        cancel.check()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_libcpp_rng_profile() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../fixtures/train-init/seed-splats.json"
        ))
        .unwrap();
        let mut rng = SeedRng::new();
        for expected in fixture["rng"]["mt19937_u32"].as_array().unwrap() {
            assert_eq!(u64::from(rng.next()), expected.as_u64().unwrap());
        }
        let mut rng = SeedRng::new();
        for expected in fixture["rng"]["uniform_f32_bits"].as_array().unwrap() {
            assert_eq!(
                u64::from(rng.uniform().to_bits()),
                expected.as_u64().unwrap()
            );
        }
        let mut rng = SeedRng::new();
        for expected in fixture["rng"]["normal_f32_bits"].as_array().unwrap() {
            let expected = f32::from_bits(expected.as_u64().unwrap() as u32);
            let actual = rng.normal();
            assert!(
                (actual - expected).abs() <= 2e-6,
                "normal {actual} != {expected}"
            );
        }
        let mut rng = SeedRng::new();
        let mut values: Vec<usize> = (0..7).collect();
        rng.shuffle(&mut values);
        assert_eq!(serde_json::json!(values), fixture["rng"]["shuffle_seven"]);
        let mut rng = SeedRng::new();
        let mut values: Vec<usize> = (0..1000).collect();
        rng.shuffle(&mut values);
        assert_eq!(
            serde_json::json!(values),
            fixture["rng"]["shuffle_thousand"]
        );
    }
}
