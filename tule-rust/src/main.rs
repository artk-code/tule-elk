use std::{
    collections::HashMap,
    env,
    fs::File,
    io::{self, BufReader},
    path::Path,
    sync::{atomic::AtomicBool, Arc},
};
use tule_rust::{
    gguf, placement,
    placement::MemoryProfile,
    runtime::{Generation, GlmToolFormat, Runtime, SamplingProfile},
};

#[cfg(feature = "gpu-vulkan")]
mod auto_placement;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
fn options(args: &[String]) -> io::Result<HashMap<String, String>> {
    let mut result = HashMap::new();
    let mut index = 0;
    while index < args.len() {
        let name = &args[index];
        if matches!(name.as_str(), "--raw" | "--no-prefix-cache" | "--fit-output-to-context") {
            result.insert(name.clone(), "true".into());
            index += 1;
            continue;
        }
        if !name.starts_with("--") || index + 1 >= args.len() {
            return Err(invalid(format!("Expected --option value near {name}")));
        }
        if result
            .insert(name.clone(), args[index + 1].clone())
            .is_some()
        {
            return Err(invalid(format!("Repeated option {name}")));
        }
        index += 2;
    }
    for name in result.keys() {
        if ![
            "--model",
            "--name",
            "--ctx",
            "--threads",
            "--backend",
            "--gpu-device",
            "--prefill-batch",
            "--inkling-secondary-cache-mib",
            "--secondary-cache-mib",
            "--gpu-weight-budget-mib",
            "--gpu-vram-mib",
            "--gpu-host-expert-budget-mib",
            "--memory-profile",
            "--resident-placement",
            "--glm-vulkan-ops",
            "--glm-tool-format",
            "--glm-tool-stream",
            "--prompt",
            "--prompt-file",
            "--max-tokens",
            "--temperature",
            "--seed",
            "--glm-sampler",
            "--inkling-sampler",
            "--listen",
            "--api-key-env",
            "--tokens",
            "--raw",
            "--no-prefix-cache",
            "--fit-output-to-context",
            "--url",
            "--method",
            "--body-file",
            "--aws-region",
            "--aws-service",
        ]
        .contains(&name.as_str())
        {
            return Err(invalid(format!("Unknown option {name}")));
        }
    }
    Ok(result)
}
fn number<T: std::str::FromStr>(
    args: &HashMap<String, String>,
    name: &str,
    default: T,
) -> io::Result<T> {
    args.get(name).map_or(Ok(default), |s| {
        s.parse().map_err(|_| invalid(format!("Invalid {name}")))
    })
}
fn requested_context(args: &HashMap<String, String>) -> io::Result<Option<usize>> {
    match args.get("--ctx").map(String::as_str) {
        None | Some("max" | "auto") => Ok(None),
        Some(value) => value
            .parse::<usize>()
            .ok()
            .filter(|n| *n > 0)
            .map(Some)
            .ok_or_else(|| invalid("--ctx must be max, auto, or a positive token count")),
    }
}

fn apply_memory_profile(
    flags: &mut HashMap<String, String>,
    runtime: &Runtime,
    profile: MemoryProfile,
) -> io::Result<()> {
    if runtime.execution_backend() == "cpu" {
        if profile != MemoryProfile::MaxSystem {
            return Err(invalid("VRAM and balanced memory profiles require a GPU backend"));
        }
        return Ok(());
    }
    #[cfg(feature = "gpu-vulkan")]
    if let tule_rust::engine::Model::Glm(model) = &runtime.model {
        if let Some(gpu) = model.batched_vulkan() {
            let (device, host) = auto_placement::preset_limits(gpu)?;
            if device < 1 << 20 {
                return Err(invalid("Vulkan reports no available device memory"));
            }
            let device_mib = number(flags, "--gpu-vram-mib", u64::MAX)?.min(device >> 20);
            flags.insert("--gpu-vram-mib".into(), device_mib.to_string());
            let host_cap = number(flags, "--gpu-host-expert-budget-mib", u64::MAX)?;
            let host_bytes = profile
                .mapped_weight_budget(model.catalog.weight_bytes, host)
                .min(host_cap.saturating_mul(1 << 20));
            let host_mib = host_bytes >> 20;
            let mapped = host_mib > 0 && model.supports_vulkan_shared_weights()?;
            if mapped {
                flags.insert("--gpu-host-expert-budget-mib".into(), host_mib.to_string());
            } else {
                flags.remove("--gpu-host-expert-budget-mib");
            }
            if mapped || profile == MemoryProfile::MaxVram {
                flags.entry("--glm-vulkan-ops".into()).or_insert_with(|| "full".into());
                return Ok(());
            }
            // With no mapped heap the smallest cache must be able to run
            // one matrix at a time, including the vocabulary projection.
            flags.entry("--glm-vulkan-ops".into()).or_insert_with(|| "matrix".into());
        }
    }
    // Other GPU paths stream encoded weights from the checkpoint into an LRU cache.
    if let Some(bytes) = profile.model_cache_budget(&runtime.model) {
        let mib = bytes.div_ceil(1 << 20).max(1);
        let cap = number(flags, "--gpu-weight-budget-mib", mib)?.min(mib);
        flags.insert("--gpu-weight-budget-mib".into(), cap.to_string());
    }
    Ok(())
}

fn select_backend(runtime: &mut Runtime, backend: &str, device: usize) -> io::Result<()> {
    #[cfg(feature = "gpu-vulkan")]
    let create_vulkan = || {
        let index = Some(device);
        let dense = matches!(&runtime.model, tule_rust::engine::Model::Llama(model)
            if model.supports_fused_vulkan())
            && std::env::var_os("TULEELK_DENSE_GPU").is_none_or(|value| value != "matrix");
        if dense {
            tule_rust::gpu::GpuBackend::new_vulkan_dense(index).or_else(|_| {
                tule_rust::gpu::GpuBackend::new_vulkan(index)
            })
        } else {
            tule_rust::gpu::GpuBackend::new_vulkan(index)
        }
    };
    match backend {
        "cpu" => Ok(()),
        "auto" => {
            #[cfg(feature = "gpu-vulkan")]
            match create_vulkan() {
                Ok(gpu) => runtime.set_gpu(Arc::new(gpu)),
                Err(error) => eprintln!("Automatic backend selected CPU: {error}"),
            }
            #[cfg(not(feature = "gpu-vulkan"))]
            let _ = (runtime, device);
            Ok(())
        }
        "vulkan" => {
            #[cfg(feature = "gpu-vulkan")]
            { runtime.set_gpu(Arc::new(create_vulkan()?)); Ok(()) }
            #[cfg(not(feature = "gpu-vulkan"))]
            Err(invalid("Vulkan requires the gpu-vulkan build feature"))
        }
        "cuda" | "rocm" | "hip" => {
            #[cfg(feature = "gpu-drivers")]
            { let gpu = if backend == "cuda" { tule_rust::gpu::GpuBackend::new_cuda(device)? }
                else { tule_rust::gpu::GpuBackend::new_rocm(device)? };
              runtime.set_gpu(Arc::new(gpu)); Ok(()) }
            #[cfg(not(feature = "gpu-drivers"))]
            Err(invalid("CUDA/ROCm require the gpu-drivers build feature and vendor driver/runtime compiler"))
        }
        _ => Err(invalid("--backend must be auto, cpu, vulkan, cuda, or rocm")),
    }
}
#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("tule: {error}");
        std::process::exit(1)
    }
}
async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or("help");
    if command == "aws-request" {
        #[cfg(feature = "aws-sigv4")]
        {
            let flags = options(&args[2..])?;
            let required = |name: &str| {
                flags
                    .get(name)
                    .map(String::as_str)
                    .ok_or_else(|| invalid(format!("{name} required")))
            };
            tule_rust::aws_transport::request(
                required("--url")?,
                flags.get("--method").map(String::as_str).unwrap_or("POST"),
                flags.get("--body-file").map(Path::new),
                required("--aws-region")?,
                required("--aws-service")?,
            )
            .await?;
            return Ok(());
        }
        #[cfg(not(feature = "aws-sigv4"))]
        {
            return Err(invalid(
                "Rebuild with cargo build --release --features aws-sigv4 to enable AWS requests",
            )
            .into());
        }
    }
    if matches!(command, "help" | "--help" | "-h") {
        println!("tule (Tule Elk inference engine)\n\n  tule inspect MODEL.gguf\n  tule plan MODEL.gguf [HOST_EXPERT_BUDGET_MIB]\n  tule generate --model MODEL.gguf --prompt TEXT [--memory-profile 1|2|3] [--raw] [--glm-sampler native|ollama | --inkling-sampler native|ollama] [--max-tokens unlimited|N]\n  tule serve --model MODEL.gguf [--memory-profile 1|2|3] [--listen 127.0.0.1:8080] [--ctx max] [--backend auto|cpu|vulkan|cuda|rocm] [--prefill-batch N] [--glm-vulkan-ops full|fused|batched|matrix] [--glm-tool-format native|ollama] [--glm-tool-stream batch|call] [--glm-sampler native|ollama | --inkling-sampler native|ollama] [--gpu-vram-mib N] [--gpu-weight-budget-mib N] [--resident-placement vram|mixed|stream] [--gpu-host-expert-budget-mib N] [--secondary-cache-mib auto|N] [--no-prefix-cache] [--fit-output-to-context]\n  tule eval --model MODEL.gguf --tokens 128000,9906 [--memory-profile 1|2|3] [--ctx max]\n  tule aws-request --url HTTPS_URL --aws-region REGION --aws-service SERVICE [--body-file FILE]\n\nMemory profiles are 1 (max-vram), 2 (balanced) and 3 (max-system).\n\nAWS requests require the aws-sigv4 build feature. Native text execution supports dense Llama, Mixtral, Qwen2, Qwen3, Qwen3MoE, GLM-4 MoE Lite and Inkling 2 fixed-depth decoders. Matrix formats include F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K and IQ4_NL. Generation defaults to unlimited output up to the remaining context. Other architectures fail explicitly.");
        return Ok(());
    }
    if matches!(command, "inspect" | "plan") {
        let path = args.get(2).ok_or_else(|| invalid("Model path required"))?;
        let c = gguf::read(BufReader::new(File::open(path)?))?;
        println!(
            "architecture={} tensors={} encoded_weight_bytes={} data_offset={}",
            c.architecture,
            c.tensors.len(),
            c.weight_bytes,
            c.data_offset
        );
        if command == "plan" {
            let mib = args.get(3).map_or(Ok(0), |s| s.parse::<u64>())?;
            let p = placement::plan(
                &c,
                mib.checked_mul(1024 * 1024)
                    .ok_or_else(|| invalid("budget overflow"))?,
            )?;
            println!(
                "proposed_resident_bytes={} proposed_host_expert_bytes={} host_layers={:?}",
                p.resident_bytes, p.host_expert_bytes, p.host_layers
            );
            println!(
                "planning only: KV, workspace, caches and actual backend allocation are separate"
            );
        }
        return Ok(());
    }
    if !matches!(command, "generate" | "serve" | "eval") {
        return Err(invalid("Unknown command; use tule --help").into());
    }
    let mut flags = options(&args[2..])?;
    let memory_profile = flags
        .get("--memory-profile")
        .map(|value| value.parse::<MemoryProfile>())
        .transpose()?;
    let tool_format = match flags.get("--glm-tool-format").map(String::as_str) {
        None => GlmToolFormat::Native,
        Some(_) if command != "serve" => return Err(invalid("--glm-tool-format applies to serve").into()),
        Some("native") => GlmToolFormat::Native,
        Some("ollama") => GlmToolFormat::Ollama,
        Some(_) => return Err(invalid("--glm-tool-format must be native or ollama").into()),
    };
    let stream_each_call = match flags.get("--glm-tool-stream").map(String::as_str) {
        Some(_) if command != "serve" => return Err(invalid("--glm-tool-stream applies to serve").into()),
        None | Some("batch") => false,
        Some("call") => true,
        Some(_) => return Err(invalid("--glm-tool-stream must be batch or call").into()),
    };
    let path = flags
        .get("--model")
        .ok_or_else(|| invalid("--model is required"))?;
    let threads = number(
        &flags,
        "--threads",
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(8),
    )?;
    if threads == 0 {
        return Err(invalid("--threads must be positive").into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let mut runtime = Runtime::load_with_context(
        Path::new(path),
        requested_context(&flags)?,
        flags
            .get("--name")
            .cloned()
            .unwrap_or("tuleelk-local".into()),
    )?;
    let legacy_cache = flags.get("--inkling-secondary-cache-mib");
    let cache_budget = flags.get("--secondary-cache-mib").or(legacy_cache);
    let automatic_cache = cache_budget.is_some_and(|v| v == "auto");
    if let Some(value) = cache_budget {
        if command != "serve" { return Err(invalid("secondary cache budget applies to serve").into()); }
        if legacy_cache.is_some() && flags.contains_key("--secondary-cache-mib") {
            return Err(invalid("choose one secondary cache budget").into());
        }
        if legacy_cache.is_some() && !matches!(&runtime.model, tule_rust::engine::Model::Inkling(_)) {
            return Err(invalid("--inkling-secondary-cache-mib requires an Inkling model").into());
        }
        if value != "auto" {
            runtime.set_secondary_cache_mib(value.parse::<u64>()
                .map_err(|_| invalid("secondary cache budget requires auto or a nonnegative MiB count"))?)?;
        }
    }
    runtime.fit_output_to_context = flags.contains_key("--fit-output-to-context");
    runtime.set_glm_tool_format(tool_format)?;
    if stream_each_call && runtime.model.catalog().architecture != "glm4moelite" {
        return Err(invalid("Per-call GLM streaming requires a GLM-4 MoE Lite checkpoint").into());
    }
    if flags.contains_key("--glm-sampler") && flags.contains_key("--inkling-sampler") {
        return Err(invalid("choose one model sampling profile").into());
    }
    if let Some(name) = flags.get("--inkling-sampler") {
        if command == "eval" || !matches!(runtime.model.catalog().architecture.as_str(), "inkling2" | "inkling2_loop") {
            return Err(invalid("--inkling-sampler applies to serving or generating with Inkling").into());
        }
        runtime.set_sampling_profile(match name.as_str() {
            "native" => SamplingProfile::Native,
            "ollama" => SamplingProfile::OllamaInkling,
            _ => return Err(invalid("--inkling-sampler must be native or ollama").into()),
        })?;
    }
    if let Some(name) = flags.get("--glm-sampler") {
        if command == "eval" {
            return Err(invalid("--glm-sampler applies to serve and generate").into());
        }
        let profile = match name.as_str() {
            "native" => SamplingProfile::Native,
            "ollama" => SamplingProfile::Ollama,
            _ => return Err(invalid("--glm-sampler must be native or ollama").into()),
        };
        runtime.set_sampling_profile(profile)?;
    }
    select_backend(&mut runtime,
        flags.get("--backend").map(String::as_str).unwrap_or("auto"),
        number(&flags, "--gpu-device", 0)?)?;
    let placement = flags.get("--resident-placement").cloned();
    let requested = placement.as_deref();
    if requested.is_some() {
        if !matches!(requested, Some("vram" | "mixed" | "stream")) {
            return Err(invalid("--resident-placement expects vram, mixed or stream").into());
        }
        if runtime.execution_backend() != "vulkan" || !matches!(&runtime.model, tule_rust::engine::Model::Llama(_)) {
            return Err(invalid("--resident-placement requires a native dense or MoE model on Vulkan").into());
        }
        if memory_profile.is_some() {
            return Err(invalid("select either --resident-placement or --memory-profile").into());
        }
        let profile = match requested {
            Some("mixed") => Some(MemoryProfile::Balanced),
            Some("stream") if !flags.contains_key("--gpu-weight-budget-mib") => Some(MemoryProfile::MaxSystem),
            _ => None,
        };
        if let Some(profile) = profile { apply_memory_profile(&mut flags, &runtime, profile)?; }
    }
    #[cfg(feature = "gpu-vulkan")]
    let profile_selected_graph = memory_profile.is_some() && !flags.contains_key("--glm-vulkan-ops");
    if let Some(profile) = memory_profile {
        apply_memory_profile(&mut flags, &runtime, profile)?;
        runtime.memory_profile = Some(profile);
        eprintln!("Memory profile {} ({})", profile.id(), profile.name());
    }
    #[cfg(feature = "gpu-vulkan")]
    let native_limits = match &runtime.model {
        tule_rust::engine::Model::Llama(model) if model.supports_fused_vulkan()
            && requested != Some("stream") && memory_profile != Some(MemoryProfile::MaxSystem) => {
            model.vulkan().and_then(|gpu| {
                let info = gpu.info();
                let qualified = (info.vendor, info.device) == (0x1002, 0x1586)
                    && info.driver.eq_ignore_ascii_case("radv");
                // Only change automatic placement on the measured platform.
                // Other adapters may still explicitly request mapped placement.
                (qualified || requested == Some("mixed") || memory_profile == Some(MemoryProfile::Balanced))
                    .then(|| auto_placement::preset_limits(gpu).ok()).flatten()
            })
        }
        _ => None,
    };
    #[cfg(feature = "gpu-vulkan")]
    let mut automatic_mixed = false;
    #[cfg(feature = "gpu-vulkan")]
    if let Some((available, _)) = native_limits {
        // Leave room for staging, workspace and growing KV. Only introduce
        // an automatic cap when the full checkpoint approaches the free heap.
        let device_mib = available.saturating_sub((available / 8).min(2 << 30)) >> 20;
        if runtime.model.encoded_weight_bytes().div_ceil(1 << 20) > device_mib {
            let manual = number(&flags, "--gpu-weight-budget-mib", u64::MAX)?;
            automatic_mixed = device_mib > 0 && requested.is_none() && memory_profile.is_none() && manual == u64::MAX;
            if device_mib > 0 {
                flags.insert("--gpu-weight-budget-mib".into(), manual.min(device_mib).to_string());
            } else if requested.is_some() {
                return Err(invalid("requested resident Vulkan graph has no device weight headroom").into());
            } else if !flags.contains_key("--gpu-weight-budget-mib") {
                // A tight or inconclusive probe can still admit individual
                // matrix uploads. Let the allocator enforce that minimum.
                apply_memory_profile(&mut flags, &runtime, MemoryProfile::MaxSystem)?;
            }
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    let native_mixed = runtime.execution_backend() == "vulkan"
        && matches!(&runtime.model, tule_rust::engine::Model::Llama(_))
        && (requested == Some("mixed") || memory_profile == Some(MemoryProfile::Balanced) || automatic_mixed);
    let memory_target = flags.get("--gpu-vram-mib");
    let vulkan_ops = flags.get("--glm-vulkan-ops").map(String::as_str);
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    let full_gpu = vulkan_ops == Some("full");
    let host_experts = flags.get("--gpu-host-expert-budget-mib");
    #[cfg(feature = "gpu-vulkan")]
    let automatic_vulkan = vulkan_ops.is_none()
        && memory_target.is_none()
        && host_experts.is_none()
        && !flags.contains_key("--gpu-weight-budget-mib")
        && auto_placement::configure(&mut runtime.model, runtime.context)?;
    #[cfg(all(feature = "gpu-drivers", not(feature = "gpu-vulkan")))]
    let automatic_vulkan = false;
    if let Some(ops) = vulkan_ops.or(memory_target.map(|_| "fused")) {
        if !matches!(ops, "full" | "fused" | "batched" | "matrix") {
            return Err(invalid("--glm-vulkan-ops must be full, fused, batched or matrix").into());
        }
        if runtime.execution_backend() != "vulkan" {
            return Err(invalid("GLM Vulkan options require a Vulkan device").into());
        }
        #[cfg(feature = "gpu-vulkan")]
        match &mut runtime.model {
            tule_rust::engine::Model::Glm(model) => {
                if ops == "fused" {
                    model.set_vulkan_fused()?;
                } else if !full_gpu {
                    model.set_vulkan_batched(ops == "batched");
                }
                if let Some(mib) = memory_target {
                    let bytes = mib.parse::<u64>()?.checked_mul(1 << 20)
                        .ok_or_else(|| invalid("GPU VRAM target overflows bytes"))?;
                    model.set_vulkan_memory_target(bytes)?;
                }
            }
            _ => return Err(invalid("GLM Vulkan options require a GLM checkpoint").into()),
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    let host_budget = host_experts.map(|value| {
        let mib: u64 = value.parse().map_err(|_| invalid("Host expert budget must be a positive MiB count"))?;
        mib.checked_mul(1024 * 1024).filter(|&n| n > 0)
            .ok_or_else(|| invalid("Invalid host expert budget"))
    }).transpose()?;
    #[cfg(feature = "gpu-vulkan")]
    if let Some(bytes) = host_budget.filter(|_| !full_gpu && !native_mixed) {
        let tule_rust::engine::Model::Glm(model) = &runtime.model else {
            return Err(invalid("--gpu-host-expert-budget-mib requires a GLM checkpoint").into());
        };
        let (experts, bytes) = model.set_vulkan_host_expert_budget(bytes)?;
        eprintln!("Vulkan host expert placement: {experts} gate/up pairs, {bytes} encoded bytes");
    }
    #[cfg(not(feature = "gpu-vulkan"))]
    if host_experts.is_some() {
        return Err(invalid("--gpu-host-expert-budget-mib requires the Vulkan build").into());
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    if let Some(value) = flags.get("--gpu-weight-budget-mib") {
        let mib: u64 = value.parse().map_err(|_| invalid("GPU weight budget must be a positive MiB count"))?;
        let bytes = mib.checked_mul(1024 * 1024).filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid GPU weight budget"))?;
        runtime.set_gpu_weight_budget(Some(bytes))?;
        #[cfg(feature = "gpu-vulkan")]
        if let tule_rust::engine::Model::Llama(model) = &runtime.model {
            let prefer_resident = requested != Some("stream") && memory_profile != Some(MemoryProfile::MaxSystem);
            let mapped_budget = if native_mixed {
                Some(native_limits.map_or(0, |(_, host)| host).min(host_budget.unwrap_or(u64::MAX)))
            } else { None };
            if !(prefer_resident && model.try_prepare_resident_vulkan(mapped_budget)?) {
                if matches!(requested, Some("vram" | "mixed")) {
                    return Err(invalid("requested resident Vulkan graph does not fit the available placement or is unsupported").into());
                }
                eprintln!("Using on-demand GPU matrix placement with a {mib} MiB device weight cap");
            }
        }
    } else if requested == Some("vram") {
        #[cfg(feature = "gpu-vulkan")]
        if let tule_rust::engine::Model::Llama(model) = &runtime.model {
            if !model.try_prepare_resident_vulkan(None)? {
                return Err(invalid("requested resident Vulkan graph is unsupported").into());
            }
        }
    } else if !full_gpu && !automatic_vulkan && runtime.execution_backend() != "cpu"
        && host_experts.is_none() && memory_target.is_none()
    {
        eprintln!("Uploading all compute weights to {}", runtime.execution_backend());
        runtime.model.prepare_gpu()?;
    }
    #[cfg(not(any(feature = "gpu-vulkan", feature = "gpu-drivers")))]
    if flags.contains_key("--gpu-weight-budget-mib") {
        return Err(invalid("GPU weight budget requires a GPU build and selected GPU backend").into());
    }
    let context = runtime.context;
    #[cfg(feature = "gpu-vulkan")]
    if full_gpu {
        let tule_rust::engine::Model::Glm(model) = &mut runtime.model else {
            return Err(invalid("full GLM requires a GLM checkpoint").into());
        };
        eprintln!("Uploading GLM expert banks and rotary factors to Vulkan");
        let placed = model.set_vulkan_full_weight_placement(context, host_budget, memory_profile.is_some());
        if let Err(error) = placed {
            if !profile_selected_graph { return Err(error.into()); }
            // The resident upload is transactional. A model larger than the
            // device budget can continue through the existing matrix cache.
            let mode = if model.set_vulkan_fused().is_ok() { "fused" } else { "batched" };
            if let Some(bytes) = host_budget { model.set_vulkan_host_expert_budget(bytes)?; }
            eprintln!("Memory profile selected budgeted {mode} execution after resident preparation failed ({error})");
        }
    }
    let prefill_batch = number(&flags, "--prefill-batch", runtime.default_prefill_batch())?;
    runtime.set_prefill_batch(prefill_batch)?;
    if automatic_cache {
        runtime.set_secondary_cache_auto();
    }
    runtime.set_prefix_cache_enabled(!flags.contains_key("--no-prefix-cache"));
    if command == "serve" {
        runtime.configure_inkling_archive_placement();
        let listen = flags
            .get("--listen")
            .map(String::as_str)
            .unwrap_or("127.0.0.1:8080");
        let address: std::net::SocketAddr = listen.parse()?;
        let key = flags
            .get("--api-key-env")
            .map(|name| env::var(name))
            .transpose()?;
        if key.as_ref().is_some_and(|s| s.is_empty()) {
            return Err(invalid("API key must not be empty").into());
        }
        if !address.ip().is_loopback() && key.is_none() {
            return Err(invalid(
                "Non-loopback serving requires --api-key-env ENVIRONMENT_VARIABLE",
            )
            .into());
        }
        let listener = tokio::net::TcpListener::bind(address).await?;
        eprintln!("Tule Elk ready at http://{address}; execution=native-rust-{}; model={}; ctx={context}; output=unlimited by default; prefill_batch={}",runtime.execution_backend(),runtime.name,runtime.prefill_batch());
        axum::serve(listener, tule_rust::api::router_with_tool_stream(Arc::new(runtime), key, stream_each_call))
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        return Ok(());
    }
    if command == "eval" {
        let tokens = flags
            .get("--tokens")
            .ok_or_else(|| invalid("--tokens is required"))?
            .split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if tokens.is_empty() {
            return Err(invalid("Empty token list").into());
        }
        let mut session = runtime.model.new_session(context)?;
        let mut rows = vec![];
        for token in tokens {
            let logits = session.eval(&runtime.model, token)?;
            let mut top: Vec<_> = logits.iter().copied().enumerate().collect();
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            top.truncate(16);
            rows.push(
                serde_json::json!({"token":token,"position":session.position()-1,"top_logits":top}),
            );
        }
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if flags.contains_key("--prompt") && flags.contains_key("--prompt-file") {
        return Err(invalid("Choose --prompt or --prompt-file").into());
    }
    let text = if let Some(path) = flags.get("--prompt-file") {
        std::fs::read_to_string(path)?
    } else {
        flags
            .get("--prompt")
            .cloned()
            .ok_or_else(|| invalid("--prompt or --prompt-file required"))?
    };
    let defaults = runtime.generation_defaults();
    let default_temperature = match defaults.sampling_profile {
        SamplingProfile::Native => 0.0, // The native generate command defaults to greedy.
        SamplingProfile::Ollama | SamplingProfile::OllamaInkling => defaults.temperature,
    };
    let mut settings = Generation {
        max_tokens: match flags.get("--max-tokens").map(String::as_str) {
            None | Some("unlimited" | "-1") => 0,
            Some(_) => {
                let cap: usize = number(&flags, "--max-tokens", 0)?;
                if cap == 0 { return Err(invalid("--max-tokens must be positive or unlimited").into()); }
                cap
            }
        },
        temperature: number(&flags, "--temperature", default_temperature)?,
        seed: number(&flags, "--seed", 1234)?,
        inkling_chat: !flags.contains_key("--raw") && matches!(runtime.model.catalog().architecture.as_str(), "inkling2" | "inkling2_loop"),
        ..defaults
    };
    let tokens = if flags.contains_key("--raw") {
        runtime.tokenizer.encode_text(&text)?
    } else {
        let prompt =
            runtime.prepare_chat_prompt(&[serde_json::json!({"role":"user","content":text})], &[], &mut settings)?;
        runtime.tokenizer.encode_special(&prompt, false)?
    };
    use std::io::Write;
    let result = runtime.generate(&tokens, &settings, &AtomicBool::new(false), |text| {
        print!("{text}");
        io::stdout().flush().is_ok()
    })?;
    println!();
    eprintln!("{}", serde_json::to_string(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn context_defaults_to_checkpoint_maximum_and_rejects_invalid_overrides() {
        assert_eq!(Generation::default().requested_output_limit(), None);
        assert_eq!(requested_context(&HashMap::new()).unwrap(), None);
        for value in ["max", "auto"] {
            assert_eq!(
                requested_context(&HashMap::from([("--ctx".into(), value.into())])).unwrap(),
                None
            );
        }
        assert_eq!(
            requested_context(&HashMap::from([("--ctx".into(), "262144".into())])).unwrap(),
            Some(262144)
        );
        for value in ["0", "-1", "garbage"] {
            assert!(requested_context(&HashMap::from([("--ctx".into(), value.into())])).is_err());
        }
    }
}
