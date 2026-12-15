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
    #[test]
    #[ignore = "requires STC_ROOT and exclusive N1X GPU"]
    fn unpack_parity() -> Result<()> {
        let root = std::env::var("STC_ROOT")?;
        let shard = Shard::open(Path::new(&root), 3, "layers.0.".into());
        let gpu = Gpu::new();
        // Cross a 128-thread grid boundary and exercise both packing paths.
        const N: usize = 1025;
        for (name, width) in [("ffn.experts.0.w1", 57), ("attn.wq_a", 95)] {
            let bytes = &shard.data(&format!("{name}.rans_slots"))[..N * width];
            let scales = &shard.data(&format!("{name}.rans_scale"))[..N * 2];
            let fp32: Row = scales
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| f16::from_le_bytes(pair).to_f32())
                .collect();
            let mut reference = vec![0.; N * 256];
            let (a, b, y) = (Dev::from(bytes), Dev::from(scales), Dev::new(N * 256 * 4));
            unsafe {
                ck(stc_rows(
                    N,
                    width,
                    bytes.as_ptr(),
                    fp32.as_ptr(),
                    std::ptr::null(),
                    reference.as_mut_ptr(),
                ));
                ck(unpack(a.0, b.0, width as i32, N as i32, y.0, gpu.bad.0));
            }
            gpu.check();
            for (actual, expected) in y.get(N * 256).into_iter().zip(reference) {
                assert!(
                    (actual - expected).abs() <= 1e-6 + 1e-5 * expected.abs(),
                    "{name}: {actual} vs {expected}"
                );
            }
        }
        Ok(())
    }
    #[test]
    fn last_selector_consumers() {
        let mut ratios = vec![0; 43];
        ratios[2..20].fill(2);
        ratios[20..40].fill(1);
        let mut cfg = json!({"compress_ratios":ratios,"num_hidden_layers":40,"num_nextn_predict_layers":3,"sliding_window":128,"kv_source_layer_ids":[2,8,14,20]});
        check_attention(&cfg).unwrap();
        cfg["compress_ratios"][37] = json!(0);
        assert!(check_attention(&cfg).is_err());
    }
}
