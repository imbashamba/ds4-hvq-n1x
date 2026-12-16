include!("device.rs");
include!("weights.rs");
include!("inputs.rs");
include!("engram.rs");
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
include!("tools.rs");
include!("server.rs");
include!("fixtures.rs");
include!("checks.rs");
#[cfg(test)]
include!("replay.rs");
#[cfg(test)]
mod campaign;
#[cfg(test)]
mod perf;

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args().collect();
    let quant = if args.get(1).is_some_and(|s| s == "--stc2") {
        args.remove(1);
        Quant::Fixed
    } else {
        Quant::Rans
    };
    let effort = if args.get(1).is_some_and(|s| s == "--reasoning-effort") {
        ensure!(args.len() >= 3, "missing reasoning effort");
        args.remove(1);
        let raw = args.remove(1);
        let value = raw
            .parse::<u64>()
            .map_or_else(|_| Value::String(raw), Value::from);
        Effort::parse(&value)?
    } else {
        Effort::HIGH
    };
    ensure!(
        args.len() >= 6,
        "expected [--stc2] [--reasoning-effort LEVEL] run|serve|test|long|bench ROOT DEPTH CONTEXT MAX_TOKENS [PROMPT]"
    );
    let root = Path::new(&args[2]);
    let depth: usize = args[3].parse()?;
    let ctx: usize = args[4].parse()?;
    let max = match args[5].as_str() {
        "auto" => None,
        value => Some(value.parse::<usize>()?),
    };
    ensure!(
        depth <= 5 && (1..=LIMIT).contains(&ctx) && max.is_none_or(|n| (1..=ctx).contains(&n)),
        "expected 0..5 draft tokens, 1..{LIMIT} context and auto or a positive reply limit within context"
    );
    let inputs = Inputs::load(root)?;
    let budget = std::env::var("DS4_STC_CACHE_GIB")
        .unwrap_or_else(|_| "48".to_string())
        .parse::<usize>()?;
    ensure!((1..=54).contains(&budget), "cache must be 1..54 GiB");
    let load = |inputs| Model::load(root, inputs, budget, depth, quant, ctx);
    match args[1].as_str() {
        "run" => {
            let prompt = args
                .get(6)
                .ok_or_else(|| anyhow::anyhow!("missing prompt"))?;
            let ids = inputs.render_chat(&json!([{"role":"user","content":prompt}]), effort)?;
            let max = reply_budget(ctx, ids.len(), max)?;
            let mut m = load(inputs);
            m.generate(&ids, max, depth, &mut Sampler::greedy(), |part| {
                use std::io::Write;
                let Delta::Content(s) = part else { return true };
                print!("{s}");
                std::io::stdout().flush().is_ok()
            });
            println!();
            Ok(())
        }
        "test" => smoke(&mut load(inputs), depth),
        "bench" => {
            ensure!(ctx >= 8400, "benchmark requires at least 8400 context");
            bench_long(&mut load(inputs), depth)
        }
        "long" => long_test(&mut load(inputs), depth),
        "serve" => serve(&mut load(inputs), ctx, max, depth, effort),
        _ => anyhow::bail!("unknown command"),
    }
}
