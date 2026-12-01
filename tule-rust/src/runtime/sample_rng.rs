//! Random draws for native sampling and the seeded Inkling llama.cpp compatibility profile.
use rand::{rngs::SmallRng, Rng, SeedableRng};

pub(super) enum SampleRng {
    Native(SmallRng),
    Inkling(Box<Mt19937>),
}

impl SampleRng {
    pub(super) fn new(profile: super::SamplingProfile, seed: u64) -> Self {
        if profile == super::SamplingProfile::OllamaInkling {
            let seed = seed as u32;
            let seed = if seed == u32::MAX { rand::random() } else { seed };
            Self::Inkling(Box::new(Mt19937::new(seed)))
        } else {
            Self::Native(SmallRng::seed_from_u64(seed))
        }
    }

    pub(super) fn choose(&mut self, ranked: &[(u32, f32)]) -> u32 {
        match self {
            Self::Native(rng) => {
                let mut draw = rng.random::<f32>() * ranked.iter().map(|x| x.1).sum::<f32>();
                for &(token, weight) in ranked {
                    draw -= weight;
                    if draw <= 0.0 { return token; }
                }
            }
            Self::Inkling(rng) => {
                // libstdc++ generate_canonical<double, 53> draws the low word first.
                let low = f64::from(rng.next());
                let high = f64::from(rng.next());
                let unit = (high + low / 4294967296.0) / 4294967296.0;
                let target = unit * ranked.iter().map(|x| f64::from(x.1)).sum::<f64>();
                let mut cumulative = 0.0;
                for &(token, weight) in ranked {
                    cumulative += f64::from(weight);
                    if cumulative >= target { return token; }
                }
            }
        }
        ranked.last().unwrap().0
    }
}

// MT19937 parameters used by std::mt19937. State belongs to a single request.
pub(super) struct Mt19937 {
    words: [u32; 624],
    at: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut words = [0u32; 624];
        words[0] = seed;
        for i in 1..624 {
            let last = words[i - 1];
            words[i] = 1812433253u32.wrapping_mul(last ^ (last >> 30)).wrapping_add(i as u32);
        }
        Self { words, at: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.at == self.words.len() {
            for i in 0..624 {
                let pair = (self.words[i] & 0x80000000) | (self.words[(i + 1) % 624] & 0x7fffffff);
                let twist = if pair & 1 == 0 { 0 } else { 0x9908b0df };
                self.words[i] = self.words[(i + 397) % 624] ^ (pair >> 1) ^ twist;
            }
            self.at = 0;
        }
        let mut y = self.words[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }
}
