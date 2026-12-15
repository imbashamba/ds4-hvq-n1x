#[cfg(test)]
mod checks {
    use super::*;
    #[test]
    fn prompt_frontier() {
        assert_eq!(FULL_TAIL, 2668);
        let end = CHUNK + 13;
        assert_eq!(prompt_pass(end, end + FULL_TAIL), Pass::Full);
        assert_eq!(prompt_pass(end, end + FULL_TAIL + 1), Pass::Compress);
        assert_eq!(prompt_pass(5120, 8192), Pass::Compress);
        assert_eq!(prompt_pass(6144, 8192), Pass::Full);
        assert_eq!(prompt_pass(8192, 8192), Pass::Full);
        let floor = 5120 + FULL_TAIL;
        let history = vec![1; 8194];
        assert_eq!(reusable(&history, &history[..8192], floor), 8191);
        assert_eq!(reusable(&history, &history[..floor], floor), 0);
        assert_eq!(reusable(&history, &history[..floor + 1], floor), floor);
        let mut edited = history.clone();
        edited[5121] = 2;
        assert_eq!(reusable(&history, &edited, floor), 0);
        assert_eq!(reusable(&history, &edited, 0), 5121);
    }
    #[test]
    fn late_raw_window() {
        let mut state = State::default();
        state.skip_to(5120);
        state.kv.resize(10 * 512, 0.);
        state.rewind(5127, 0);
        assert_eq!(state.kv.len(), 7 * 512);
        state.rewind(0, 0);
        assert_eq!(state.base, 0);
        assert!(state.kv.is_empty());
    }
    #[test]
    fn rejected_pair_boundaries() {
        for ratio in [0, 1, 2] {
            for pos in 4..=10 {
                let mut state = State {
                    kv: vec![0.; 12 * 512],
                    base: 0,
                    complete: 12usize.checked_div(ratio).unwrap_or(0),
                    pairs: vec![0.; 6 * 1024 * usize::from(ratio == 2)],
                };
                state.rewind(pos, ratio);
                assert_eq!(state.kv.len(), pos * 512);
                if let Some(complete) = pos.checked_div(ratio) {
                    assert_eq!(state.complete, complete);
                }
                if ratio == 2 {
                    assert_eq!(state.pairs.len(), pos.div_ceil(2) * 1024);
                }
            }
        }
    }
    #[test]
    fn rotary_chunk_positions() {
        for ratio in [1, 0] {
            let original: Row = (0..4096).map(|i| (i as f32).sin()).collect();
            let mut q = original.clone();
            rotate_rows(&mut q, 512, 2, 8191, 1, ratio, Rotation::Forward);
            let mut split = original.clone();
            for (j, row) in split.chunks_exact_mut(1024).enumerate() {
                rotate_rows(row, 512, 2, 8191 + j, 1, ratio, Rotation::Forward)
            }
            assert_eq!(split, q);
            rotate_rows(&mut q, 512, 2, 8191, 1, ratio, Rotation::Inverse);
            assert!(q.iter().zip(original).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }
    #[test]
    fn sampler_modes() {
        let x = [-2., -1., 3., 2.9];
        assert_eq!(Sampler::greedy().sample(&x), 2);
        let config = json!({"temperature":1.0,"top_p":0.95,"seed":42});
        let mut a = Sampler::from_request(&config).unwrap();
        let mut b = Sampler::from_request(&config).unwrap();
        let seq: Vec<_> = (0..64).map(|_| a.sample(&x)).collect();
        assert!(seq.contains(&2) && seq.contains(&3));
        assert!(seq.iter().all(|&v| v == b.sample(&x) && v >= 2));
        assert!(Sampler::from_request(&json!({"temperature":-1})).is_err());
        assert!(Sampler::from_request(&json!({"top_p":0})).is_err());
    }
    #[test]
    fn identity_mix() {
        let h: Row = (0..HC * 2).map(|i| i as f32).collect();
        let y = Mix::split(&h, &identity(2));
        assert_eq!(&y[..H], &h[..H]);
        assert_eq!(&y[H..], &h[HC..HC + H]);
    }
}
