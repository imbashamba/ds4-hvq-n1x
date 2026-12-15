include!("device.rs");
include!("weights.rs");
include!("inputs.rs");
fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-20)
        .sqrt()
        .recip()
}
fn sig(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
include!("layer.rs");
include!("route.rs");
include!("model.rs");
include!("generate.rs");
include!("sampler.rs");
include!("server.rs");
include!("fixtures.rs");
include!("checks.rs");
#[cfg(test)]
include!("replay.rs");
#[cfg(test)]
mod perf;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() >= 6,
        "expected run|serve|test|long ROOT DEPTH CONTEXT MAX_TOKENS [PROMPT]"
    );
    let root = Path::new(&args[2]);
    let depth: usize = args[3].parse()?;
    let ctx: usize = args[4].parse()?;
    let max: usize = args[5].parse()?;
    ensure!(
        depth <= 5 && ctx <= LIMIT && max > 0 && max <= ctx,
        "expected 0..5 draft tokens and 1..16384 context"
    );
    let inputs = Inputs::load(root)?;
    let budget = std::env::var("DS4_STC_CACHE_GIB")
        .unwrap_or_else(|_| "48".to_string())
        .parse::<usize>()?;
    ensure!((1..=54).contains(&budget), "cache must be 1..54 GiB");
    let load = |inputs| Model::load(root, inputs, budget, depth);
    match args[1].as_str() {
        "run" => {
            let prompt = args
                .get(6)
                .ok_or_else(|| anyhow::anyhow!("missing prompt"))?;
            let ids = inputs.render(&json!([{"role":"user","content":prompt}]))?;
            ensure!(ids.len() <= ctx - max, "prompt plus output exceeds context");
            let mut m = load(inputs);
            m.generate(&ids, max, depth, &mut Sampler::greedy(), |s| {
                use std::io::Write;
                print!("{s}");
                std::io::stdout().flush().is_ok()
            });
            println!();
            Ok(())
        }
        "test" => smoke(&mut load(inputs), depth),
        "long" => long_test(&mut load(inputs), depth),
        "serve" => serve(&mut load(inputs), ctx, max, depth),
        _ => anyhow::bail!("unknown command"),
    }
}
