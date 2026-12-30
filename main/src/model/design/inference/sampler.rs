// picks the next token from the logits, on the CPU
// the same as the old engine's sampler (the one from run.c), now with the softmax of the Cpu backend.
// later this can become a kernel, see "sample on the GPU" in notes.md

use crate::model::design::backend::cpu::softmax;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub struct Sampler {
    temperature: f32,                   // 0 always takes the most likely token, higher is more random
    topp: f32,                          // only pick from the most likely tokens that add up to this
    rng: StdRng,
    probs: Vec<f32>,                    // buffer, the logits turned into probabilities  (vocab_size, )
    candidates: Vec<(f32, usize)>,      // buffer for top-p, (probability, token id)
}

impl Sampler {
    /// the same seed gives the same text again
    pub fn new(vocab_size: usize, temperature: f32, topp: f32, seed: u64) -> Sampler {
        Sampler {
            temperature,
            topp,
            rng: StdRng::seed_from_u64(seed),
            probs: vec![0.0; vocab_size],
            candidates: Vec::with_capacity(vocab_size),
        }
    }

    /// logits -> the id of the next token
    pub fn sample(&mut self, logits: &[f32]) -> usize {
        if self.temperature == 0.0 {
            return sample_argmax(logits);
        }
        // a low temperature makes the gaps between the logits bigger, so the top tokens win more often
        for (prob, logit) in self.probs.iter_mut().zip(logits) {
            *prob = logit / self.temperature;
        }
        softmax(&mut self.probs);
        // the coin is a random number from 0 up to (not including) 1
        let coin: f32 = self.rng.random();
        if self.topp <= 0.0 || self.topp >= 1.0 {
            sample_mult(&self.probs, coin)
        } else {
            sample_topp(&self.probs, self.topp, &mut self.candidates, coin)
        }
    }
}

/// the position of the biggest value, the first one if there is a tie
pub fn sample_argmax(logits: &[f32]) -> usize {
    let mut max_i = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[max_i] {
            max_i = i;
        }
    }
    max_i
}

// think of the probabilities as pieces of a line from 0 to 1, a likely token has a long piece.
// the coin is a point on that line, and the token whose piece it lands in is picked
pub(crate) fn sample_mult(probs: &[f32], coin: f32) -> usize {
    let mut cdf = 0.0;
    for (i, prob) in probs.iter().enumerate() {
        cdf += prob;
        if coin < cdf {
            return i;
        }
    }
    // rounding errors can leave the total just under 1
    probs.len() - 1
}

// same idea, but only with the smallest group of likely tokens that adds up to more than topp,
// so the model never says something very unlikely
pub(crate) fn sample_topp(probs: &[f32], topp: f32, candidates: &mut Vec<(f32, usize)>, coin: f32) -> usize {
    // tokens below the cutoff can never be in the group, leaving them out makes the sort faster
    let cutoff = (1.0 - topp) / (probs.len() - 1) as f32;
    candidates.clear();
    candidates.extend(probs.iter().enumerate().filter(|&(_, &p)| p >= cutoff).map(|(i, &p)| (p, i)));
    // with a very small topp not even the most likely token reaches the cutoff
    if candidates.is_empty() {
        return sample_argmax(probs);
    }
    // most likely first
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    // keep the group up to and including the token that goes past topp
    let mut total = 0.0;
    let mut kept = candidates.len();
    for (i, (prob, _)) in candidates.iter().enumerate() {
        total += prob;
        if total > topp {
            kept = i + 1;
            break;
        }
    }

    // the group adds up to total and not to 1, so scale the coin to match
    let r = coin * total;
    let mut cdf = 0.0;
    for &(prob, id) in &candidates[..kept] {
        cdf += prob;
        if r < cdf {
            return id;
        }
    }
    candidates[kept - 1].1
}
