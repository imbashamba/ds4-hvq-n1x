//! Standalone native Varloop text runner. The token-ID path also works on fixture GGUFs.
use ds4_core::{varloop::Session, GgufFile, ModelFamily, Vocab};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

const HELP: &str = concat!(
    "ds4-varloop -m MODEL.gguf (--tokens 1,2,3 | -p TEXT) [--passes 1..5] ",
    "[-n COUNT] [--backend cpu|cuda] [--dump-logits FILE | --dump-last-logits FILE] ",
    "[--timings] [--adaptive-margin FLOAT | --prefill-passes COUNT] [--stop-token ID]\n",
    "-p takes raw completion text. Logit dumps use little-endian FP32. ",
    "--prefill-passes chooses the first token at lower depth, then rebuilds the prefix at --passes."
);

fn run() -> Result<(), String> {
    let mut it = env::args().skip(1);
    let (mut path, mut prompt, mut ids, mut dump) = (None, None, None, None);
    let mut passes = None;
    let mut count = 1usize;
    let mut cuda = cfg!(feature = "varloop-cuda");
    let mut timings = false;
    let mut adaptive_margin = None;
    let mut prefill_passes = None;
    let mut stop_token = None;
    let mut dump_all = false;
    while let Some(arg) = it.next() {
        if arg == "--help" || arg == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        if arg == "--timings" {
            timings = true;
            continue;
        }
        let v = it
            .next()
            .ok_or_else(|| format!("missing value for {arg}"))?;
        match arg.as_str() {
            "-m" | "--model" => path = Some(PathBuf::from(v)),
            "-p" => prompt = Some(v),
            "--tokens" => {
                ids = Some(
                    v.split(',')
                        .map(|t| t.parse::<u32>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| "invalid token ID list")?,
                )
            }
            "--passes" => passes = Some(v.parse().map_err(|_| "invalid pass count")?),
            "--prefill-passes" => {
                prefill_passes = Some(
                    v.parse::<usize>()
                        .map_err(|_| "invalid prefill pass count")?,
                )
            }
            "--stop-token" => {
                stop_token = Some(v.parse::<usize>().map_err(|_| "invalid stop token")?)
            }
            "--adaptive-margin" => {
                let margin: f32 = v.parse().map_err(|_| "invalid adaptive margin")?;
                if !margin.is_finite() || margin < 0.0 {
                    return Err("adaptive margin must be finite and nonnegative".into());
                }
                adaptive_margin = Some(margin);
            }
            "-n" => count = v.parse().map_err(|_| "invalid generation length")?,
            "--backend" => {
                cuda = match v.as_str() {
                    "cpu" => false,
                    "cuda" => true,
                    _ => return Err("expected cpu or cuda".into()),
                }
            }
            "--dump-logits" | "--dump-last-logits" => {
                if dump.is_some() {
                    return Err("choose one logit dump".into());
                }
                dump_all = arg == "--dump-logits";
                dump = Some(PathBuf::from(v));
            }
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let path = path.ok_or(HELP)?;
    if ids.is_some() == prompt.is_some() {
        return Err("choose --tokens or -p".into());
    }
    let vocab = if prompt.is_some() {
        let file = GgufFile::open(&path).map_err(|e| e.to_string())?;
        Some(Vocab::load(&file, ModelFamily::Inkling2Vq).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let tokens = match (ids, &vocab, prompt) {
        (Some(ids), _, _) => ids,
        (_, Some(v), Some(p)) => v.encode_text(&p).into_iter().map(|t| t as u32).collect(),
        _ => unreachable!(),
    };
    if tokens.is_empty() {
        return Err("empty token sequence".into());
    }
    if adaptive_margin.is_some() && passes != Some(4) {
        return Err("adaptive margin requires --passes 4".into());
    }
    if let Some(shallow) = prefill_passes {
        if adaptive_margin.is_some() || !passes.is_some_and(|full| shallow > 0 && shallow < full) {
            return Err(
                "--prefill-passes requires a larger --passes and no adaptive margin".into(),
            );
        }
    }
    let mut model = Session::open(&path, passes, cuda)?;
    if let Some(shallow) = prefill_passes {
        model.lower_passes(shallow)?;
    }
    // Refuse to truncate the mapped model or a previously saved run.
    let mut writer = dump
        .map(|p| File::create_new(p).map(BufWriter::new))
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut logits = None;
    let start = Instant::now();
    for (i, &t) in tokens.iter().enumerate() {
        logits = model.step(t, (writer.is_some() && dump_all) || i + 1 == tokens.len())?;
        if let Some(out) = &mut writer {
            if let Some(row) = &logits {
                for z in row {
                    out.write_all(&z.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
    }
    if let Some(mut out) = writer {
        out.flush().map_err(|e| e.to_string())?;
    }
    let mut out = std::io::stdout().lock();
    let decode_start = Instant::now();
    let mut decode_steps = 0;
    let mut depth = passes.unwrap_or_default();
    let mut decode_passes = Vec::new();
    let mut backfill = std::time::Duration::ZERO;
    for i in 0..count {
        let values = logits.take().unwrap();
        if !values.iter().all(|v| v.is_finite()) {
            return Err("non-finite logits".into());
        }
        let best = values
            .iter()
            .enumerate()
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
            .unwrap()
            .0;
        if stop_token == Some(best) {
            eprintln!("stop token {best}");
            break;
        }
        if let Some(v) = &vocab {
            if v.is_stop(best as i32) {
                break;
            }
            out.write_all(&v.token_text(best as i32))
                .map_err(|e| e.to_string())?;
        } else {
            write!(out, "{}{best}", if i == 0 { "" } else { "," }).map_err(|e| e.to_string())?;
        }
        if i + 1 < count {
            if i == 0 && prefill_passes.is_some() {
                // Deeper visits have no prefix history after shallow prefill.
                let begin = Instant::now();
                model.reset_to_full_depth();
                for &token in &tokens {
                    let _ = model.step(token, false)?;
                }
                backfill = begin.elapsed();
            }
            if let Some(margin) = adaptive_margin.filter(|_| depth == 4) {
                let second = values
                    .iter()
                    .enumerate()
                    .filter(|(id, _)| *id != best)
                    .map(|(_, &value)| value)
                    .fold(f32::NEG_INFINITY, f32::max);
                if values[best] - second >= margin {
                    model.lower_passes(2)?;
                    depth = 2;
                }
            }
            logits = model.step(best as u32, true)?;
            decode_steps += 1;
            if adaptive_margin.is_some() {
                decode_passes.push(depth);
            }
        }
    }
    if adaptive_margin.is_some() {
        eprintln!("prefill passes 4; decode passes {decode_passes:?}");
    }
    if timings {
        if !backfill.is_zero() {
            eprintln!(
                "full-depth backfill {} tokens {:.3} ms",
                tokens.len(),
                backfill.as_secs_f64() * 1000.
            );
        }
        eprintln!(
            "prefill {} tokens {:.3} ms, decode {} steps {:.3} ms",
            tokens.len(),
            decode_start.duration_since(start).as_secs_f64() * 1000.,
            decode_steps,
            (decode_start.elapsed() - backfill).as_secs_f64() * 1000.
        );
    }
    writeln!(out).map_err(|e| e.to_string())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
