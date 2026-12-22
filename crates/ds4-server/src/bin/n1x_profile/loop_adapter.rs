//! The native layout is fixed to unpopulist's v41-1214-step000060.
//! Check exact content before decoding any offsets or dimensions.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

const PARAMS: usize = 31_481_856;

fn verified(path: &Path, hash: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(96 << 20).read_to_end(&mut data))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let actual: String = Sha256::digest(&data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if actual != hash {
        return Err(format!(
            "{} is not the verified step-60 file",
            path.display()
        ));
    }
    Ok(data)
}

struct Tensors {
    bytes: Vec<u8>,
    header: Value,
    start: usize,
}

impl Tensors {
    fn open(path: &Path, hash: &str) -> Result<Self, String> {
        let bytes = verified(path, hash)?;
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header = serde_json::from_slice(&bytes[8..start]).map_err(|e| e.to_string())?;
        Ok(Self {
            bytes,
            header,
            start,
        })
    }

    fn append(
        &self,
        out: &mut Vec<f32>,
        key: &str,
        rows: usize,
        cols: usize,
        transpose: bool,
    ) -> Result<(), String> {
        let t = &self.header[key];
        if t["dtype"] != "F32" || t["shape"] != serde_json::json!([rows, cols]) {
            return Err(format!("wrong shape or dtype for {key}"));
        }
        let offset = |i: usize| t["data_offsets"][i].as_u64().unwrap() as usize + self.start;
        let raw = &self.bytes[offset(0)..offset(1)];
        if raw.len() != rows * cols * 4 {
            return Err(format!("wrong length for {key}"));
        }
        let base = out.len();
        out.resize(base + rows * cols, 0.);
        for (i, chunk) in raw.chunks_exact(4).enumerate() {
            let j = if transpose {
                i % cols * rows + i / cols
            } else {
                i
            };
            out[base + j] = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(())
    }
}

pub(super) fn pack(dir: &Path) -> Result<Vec<f32>, String> {
    verified(
        &dir.join("loop.json"),
        "ca85cf608c9885f18c85cbfc662c9fd2aa1fd894b32c9fb43e73db5062bae3f2",
    )?;
    let mut out = Vec::with_capacity(PARAMS);
    let entry = Tensors::open(
        &dir.join("entry.safetensors"),
        "1a171ba1e2b28a37122866f0831d134c27873b2d2afece6077c8358d0d8502b0",
    )?;
    for p in 1..=2 {
        for (name, rows, cols) in [
            ("a", 10240, 128),
            ("b", 128, 5120),
            ("gs", 4, 5120),
            ("gm", 4, 5120),
        ] {
            entry.append(
                &mut out,
                &format!("entry.p{p}.{name}"),
                rows,
                cols,
                name == "a",
            )?;
        }
    }
    drop(entry);
    for (name, layers, hash) in [
        (
            "core",
            24..36,
            "926e572f4c738e56f78aaef75ac9cc6b1dc7b101d3e9b84e395c6ffc7cc72093",
        ),
        (
            "coda",
            36..38,
            "753e44f86eab19b7cb208d438299a88ffa0da41b2ed07e2f22222c9dcfe31c97",
        ),
    ] {
        let t = Tensors::open(&dir.join(name).join("adapter.safetensors"), hash)?;
        for l in layers {
            // Same site order as cuda/ds41_lora.cuh, with one pair per output group.
            for (target, k, m, groups) in [
                ("attn.linears.wkv", 5120, 512, 1),
                ("attn.linears.wq_a", 5120, 1280, 1),
                ("attn.linears.wq_b", 1280, 32768, 1),
                ("attn.linears.wo_a", 4096, 1024, 8),
                ("attn.linears.wo_b", 8192, 5120, 1),
                ("ffn.shared_experts.w1", 5120, 2304, 1),
                ("ffn.shared_experts.w3", 5120, 2304, 1),
                ("ffn.shared_experts.w2", 2304, 5120, 1),
            ] {
                for group in 0..groups {
                    let mut stem = format!("blocks.{l}.{target}");
                    if groups > 1 {
                        stem.push_str(&format!(".g{group}"));
                    }
                    t.append(&mut out, &format!("{stem}.lora_a"), k, 16, true)?;
                    t.append(&mut out, &format!("{stem}.lora_b"), 16, m, false)?;
                }
            }
        }
    }
    if out.len() != PARAMS || !out.iter().all(|x| x.is_finite()) {
        return Err("invalid packed LoopLoRA weights".into());
    }
    Ok(out)
}
