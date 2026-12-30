// the sampler of the new engine: the old tests, and the same tokens as the old sampler

use crate::legacy::sampler::Sampler as OldSampler;
use crate::model::design::inference::sampler::{sample_argmax, sample_mult, sample_topp, Sampler};

const PROBS: [f32; 4] = [0.125, 0.5, 0.125, 0.25];

#[test]
fn argmax_takes_the_first_biggest() {
    assert_eq!(sample_argmax(&[-3.0, 2.0, -1.0, 2.0]), 1);
}

#[test]
fn mult_walks_through_the_probabilities() {
    // running total: 0.125, 0.625, 0.75, 1.0
    assert_eq!(sample_mult(&PROBS, 0.0), 0);
    assert_eq!(sample_mult(&PROBS, 0.125), 1);
    assert_eq!(sample_mult(&PROBS, 0.7), 2);
    assert_eq!(sample_mult(&PROBS, 0.99), 3);
}

#[test]
fn topp_never_picks_the_unlikely_tokens() {
    // 0.5 + 0.25 is already more than 0.7, so only tokens 1 and 3 are left
    let mut candidates = vec![];
    assert_eq!(sample_topp(&PROBS, 0.7, &mut candidates, 0.0), 1);
    assert_eq!(sample_topp(&PROBS, 0.7, &mut candidates, 0.6), 1);
    assert_eq!(sample_topp(&PROBS, 0.7, &mut candidates, 0.7), 3);
    assert_eq!(sample_topp(&PROBS, 0.7, &mut candidates, 0.99), 3);
}

#[test]
fn a_tiny_topp_takes_the_most_likely_token() {
    // the cutoff is 0.95, and no token is that likely
    assert_eq!(sample_topp(&[0.4, 0.6], 0.05, &mut vec![], 0.5), 1);
}

#[test]
fn temperature_zero_is_greedy() {
    let mut s = Sampler::new(4, 0.0, 0.9, 1);
    assert_eq!(s.sample(&[0.0, 1.0, 5.0, 2.0]), 2);
}

#[test]
fn the_same_seed_gives_the_same_tokens() {
    let logits = [1.0, 1.1, 1.2, 1.3];
    let run = |seed| {
        let mut s = Sampler::new(4, 1.0, 0.9, seed);
        (0..50).map(|_| s.sample(&logits)).collect::<Vec<_>>()
    };
    assert_eq!(run(7), run(7));
    assert_ne!(run(7), run(8));
}

#[test]
fn tokens_come_up_as_often_as_their_probability() {
    // topp of 1 turns top-p off
    let logits = PROBS.map(f32::ln);
    let mut s = Sampler::new(4, 1.0, 1.0, 3);
    let mut counts = [0.0; 4];
    for _ in 0..20_000 {
        counts[s.sample(&logits)] += 1.0 / 20_000.0;
    }
    for (count, prob) in counts.iter().zip(PROBS) {
        assert!((count - prob).abs() < 0.02, "{counts:?}");
    }
}

// the new one only changed where the softmax comes from, so it has to pick the same tokens
#[test]
fn same_tokens_as_the_old_sampler() {
    // 1000 made-up logits, a few likely tokens and a long tail, like a real model gives
    let logits: Vec<f32> = (0..1000).map(|i| ((i * 7919) % 1000) as f32 / 100.0 - (i % 13) as f32).collect();
    for (temperature, topp) in [(1.0, 0.9), (0.8, 0.95), (1.2, 1.0), (0.0, 0.9)] {
        let mut new = Sampler::new(1000, temperature, topp, 42);
        let mut old = OldSampler::build_sampler(1000, temperature, topp, 42);
        let a: Vec<usize> = (0..2000).map(|_| new.sample(&logits)).collect();
        let b: Vec<usize> = (0..2000).map(|_| old.sample(&logits)).collect();
        assert_eq!(a, b, "temperature {temperature}, topp {topp}");
    }
}
