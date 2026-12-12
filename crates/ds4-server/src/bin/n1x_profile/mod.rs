use ds4_core::{Backend, MaxSeqs, MtpMode, ServingRequest};
use ds4_server::ServerConfig;
use std::path::Path;

pub(super) fn serve(
    model: &Path,
    cfg: &ServerConfig,
    req: &ServingRequest,
    backend: Backend,
    flags: &[String],
    threads: i32,
    override_draft: Option<&str>,
) -> Result<i32, String> {
    for flag in flags {
        if !matches!(
            flag.as_str(),
            "--profile"
                | "-m"
                | "--model"
                | "--model-id"
                | "--host"
                | "--port"
                | "--listen"
                | "--backend"
                | "--cuda"
                | "-c"
                | "--ctx"
                | "--max-seqs"
                | "--mtp"
                | "--mtp-mode"
                | "--mtp-draft"
                | "-t"
                | "--threads"
                | "--check-config"
                | "--no-update-check"
        ) {
            return Err(format!(
                "{flag} is unsupported by the native N1X Qwen serving profile"
            ));
        }
    }
    let width = req.mtp_draft.unwrap_or(3);
    let context = if flags.iter().any(|f| matches!(f.as_str(), "-c" | "--ctx")) {
        cfg.ctx
    } else {
        262144
    };
    let slots = match req.max_seqs {
        MaxSeqs::Auto => 8,
        MaxSeqs::Off => 1,
        MaxSeqs::Fixed(n) => n,
    };
    if !(1..=262144).contains(&context) || !(1..=8).contains(&slots) || !(1..=7).contains(&width) {
        return Err("Qwen expects context 1..262144, slots 1..8 and draft tokens 1..7".into());
    }
    let mut cmd = ds4_core::launch_profile::qwen_command(
        model,
        override_draft,
        (req.mtp_mode != MtpMode::Off).then_some(width as u32),
        backend,
        false,
    )?;
    let id = if flags.iter().any(|f| f == "--model-id") {
        &cfg.model_id
    } else {
        "qwen/qwen38fn-best"
    };
    cmd.args([
        "--alias",
        id,
        "--host",
        &cfg.listen_host,
        "--port",
        &cfg.listen_port.to_string(),
        "-c",
        &context.to_string(),
        "-np",
        &slots.to_string(),
        "--kv-unified",
        "--kv-unified-per-slot",
        &context.to_string(),
        "-t",
        &(if threads > 0 { threads } else { 12 }).to_string(),
        "-b",
        "8192",
        "-ub",
        "512",
        "--fit",
        "off",
        "--no-repack",
        "--load-mode",
        "mmap",
        "--cache-prompt",
        "--jinja",
        "--offline",
        "--no-warmup",
        "--no-ui",
        "--cors-origins",
        "localhost",
        "--timeout",
        "3600",
    ]);
    eprintln!(
        "qwen38fn-best: target={} slots={slots} shared_context={context} draft={:?} width={width}",
        model.display(),
        req.mtp_mode
    );
    if req.check_config {
        return Ok(0);
    }
    cmd.status()
        .map_err(|e| format!("native N1X server: {e}"))?
        .code()
        .ok_or("native N1X server terminated".into())
}

pub(super) fn serve_ds41(
    model: &Path,
    cfg: &ServerConfig,
    req: &ServingRequest,
    backend: Backend,
    flags: &[String],
) -> Result<i32, String> {
    if let Some(flag) = flags.iter().find(|f| {
        !matches!(
            f.as_str(),
            "--profile"
                | "-m"
                | "--model"
                | "--backend"
                | "--cuda"
                | "--port"
                | "--host"
                | "--listen"
                | "-c"
                | "--ctx"
                | "--max-seqs"
                | "--mtp-mode"
                | "--mtp"
                | "--mtp-draft"
                | "--check-config"
        )
    }) {
        return Err(format!("{flag} is unsupported by the N1X ds41f profile"));
    }
    if cfg.listen_host != "127.0.0.1" && cfg.listen_host != "localhost" {
        return Err("the N1X ds41f endpoint binds to localhost".into());
    }
    let context = if flags.iter().any(|s| s == "-c" || s == "--ctx") {
        cfg.ctx
    } else {
        250000
    };
    let device = match backend {
        Backend::Cuda => "cuda",
        Backend::Cpu => "cpu",
        _ => return Err("N1X requires CUDA or CPU".into()),
    };
    let sibling = model
        .parent()
        .and_then(Path::parent)
        .map(|dir| dir.join("dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"));
    let draft = req
        .mtp_path
        .as_deref()
        .map(std::path::PathBuf::from)
        .or(sibling);
    let draft =
        draft.filter(|p| p.is_file() && backend == Backend::Cuda && req.mtp_mode != MtpMode::Off);
    let width = req.mtp_draft.unwrap_or(3);
    if !(1..=5).contains(&width)
        || (draft.is_none()
            && (req.mtp_mode == MtpMode::On || req.mtp_path.is_some() || req.mtp_draft.is_some()))
    {
        return Err(
            "DSpark requires CUDA, enabled MTP, a matching draft GGUF and width 1..5".into(),
        );
    }
    let exe = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name("ds4-gguf-server.exe");
    let mut cmd = std::process::Command::new(exe);
    if let Some(path) = draft {
        eprintln!(
            "ds41f: DSpark {} (maximum {width} draft tokens)",
            path.display()
        );
        cmd.env("LLAMA_ARG_SPEC_TYPE", "draft-dspark")
            .env("LLAMA_ARG_SPEC_DRAFT_MODEL", path)
            .env("LLAMA_ARG_SPEC_DRAFT_N_MAX", width.to_string())
            .env("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "99");
    } else {
        eprintln!("ds41f: DSpark off");
        cmd.env("LLAMA_ARG_SPEC_TYPE", "none")
            .env_remove("LLAMA_ARG_SPEC_DRAFT_MODEL");
    }
    if req.check_config {
        return Ok(0);
    }
    cmd.arg("--ds41f")
        .arg(std::process::id().to_string())
        .arg(model)
        .args([device, &context.to_string(), &cfg.listen_port.to_string()]);
    // Both launchers inherit the same default from the native server.
    match req.max_seqs {
        MaxSeqs::Auto => {}
        MaxSeqs::Off => {
            cmd.arg("1");
        }
        MaxSeqs::Fixed(n) => {
            cmd.arg(n.to_string());
        }
    }
    cmd.status()
        .map_err(|e| e.to_string())?
        .code()
        .ok_or("native ds41f server terminated".into())
}
