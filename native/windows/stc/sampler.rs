use rand::{rngs::StdRng, Rng, SeedableRng};
struct Sampler {
    temp: f32,
    p: f32,
    rng: StdRng,
}
impl Sampler {
    fn greedy() -> Self {
        Self {
            temp: 0.,
            p: 1.,
            rng: StdRng::seed_from_u64(0),
        }
    }
    fn from_request(v: &Value) -> Result<Self> {
        let temp = v
            .get("temperature")
            .map_or(Some(1.), Value::as_f64)
            .unwrap_or(-1.);
        let p = v
            .get("top_p")
            .map_or(Some(0.95), Value::as_f64)
            .unwrap_or(-1.);
        ensure!(
            (0.0..=2.0).contains(&temp) && p > 0. && p <= 1.,
            "invalid temperature or top_p"
        );
        let rng = match v.get("seed") {
            Some(s) => StdRng::seed_from_u64(
                s.as_u64()
                    .ok_or_else(|| anyhow::anyhow!("expected unsigned seed"))?,
            ),
            None => StdRng::from_os_rng(),
        };
        Ok(Self {
            temp: temp as f32,
            p: p as f32,
            rng,
        })
    }
    fn is_greedy(&self) -> bool {
        self.temp < 1e-6
    }
    fn sample(&mut self, logits: &[f32]) -> u32 {
        let top = best(logits);
        if self.is_greedy() {
            return top;
        }
        let mut weights: Vec<_> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                (
                    i as u32,
                    ((v - logits[top as usize]) / self.temp).exp() as f64,
                )
            })
            .collect();
        weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let cutoff = self.p as f64 * weights.iter().map(|e| e.1).sum::<f64>();
        let mut den = 0.;
        for e in &weights {
            den += e.1;
            if den >= cutoff {
                break;
            }
        }
        let mut draw = self.rng.random::<f64>() * den;
        for (id, w) in weights {
            if draw < w {
                return id;
            }
            draw -= w
        }
        top
    }
}
