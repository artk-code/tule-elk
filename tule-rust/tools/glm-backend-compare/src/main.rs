// A single Rust process drives either Tule Vulkan or llama.cpp's C API. Both
// backends produce a synchronized, host-visible score vector and use one argmax.
use serde_json::{json, Value};
use std::{
    env,
    ffi::{c_char, c_void, CString},
    fs, io,
    path::Path,
    ptr, slice,
    sync::Arc,
    time::Instant,
};
use tule_rust::{glm::Model, gpu::GpuBackend};
#[repr(C)]
struct Batch {
    n: i32,
    token: *mut i32,
    embedding: *mut f32,
    pos: *mut i32,
    nseq: *mut i32,
    seq: *mut *mut i32,
    logits: *mut i8,
}
extern "C" {
    fn open_model(path: *const c_char, plugins: *const c_char) -> *mut c_void;
    fn new_context(model: *mut c_void) -> *mut c_void;
    fn llama_model_get_vocab(model: *const c_void) -> *const c_void;
    fn llama_vocab_n_tokens(vocab: *const c_void) -> i32;
    fn llama_vocab_is_eog(vocab: *const c_void, token: i32) -> bool;
    fn llama_token_to_piece(
        vocab: *const c_void,
        token: i32,
        buf: *mut c_char,
        len: i32,
        lstrip: i32,
        special: bool,
    ) -> i32;
    fn llama_decode(ctx: *mut c_void, batch: Batch) -> i32;
    fn llama_synchronize(ctx: *mut c_void);
    fn llama_get_logits_ith(ctx: *mut c_void, index: i32) -> *mut f32;
    fn llama_free(ctx: *mut c_void);
    fn llama_model_free(model: *mut c_void);
    fn llama_backend_free();
}
struct GgmlModel(*mut c_void);
impl Drop for GgmlModel {
    fn drop(&mut self) {
        unsafe {
            llama_model_free(self.0);
            llama_backend_free()
        }
    }
}
struct GgmlSession(*mut c_void, usize);
impl Drop for GgmlSession {
    fn drop(&mut self) {
        unsafe { llama_free(self.0) }
    }
}
impl GgmlSession {
    fn eval(&mut self, tokens: &mut [i32], output: bool) -> io::Result<&[f32]> {
        let mut wanted = vec![0i8; tokens.len()];
        *wanted.last_mut().unwrap() = i8::from(output);
        let b = Batch {
            n: tokens.len() as i32,
            token: tokens.as_mut_ptr(),
            embedding: ptr::null_mut(),
            pos: ptr::null_mut(),
            nseq: ptr::null_mut(),
            seq: ptr::null_mut(),
            logits: wanted.as_mut_ptr(),
        };
        unsafe {
            if llama_decode(self.0, b) != 0 {
                return Err(io::Error::other("llama_decode failed"));
            }
            llama_synchronize(self.0);
            if !output {
                return Ok(&[]);
            }
            let p = llama_get_logits_ith(self.0, -1);
            if p.is_null() {
                return Err(io::Error::other("missing logits"));
            }
            Ok(slice::from_raw_parts(p, self.1))
        }
    }
}
fn best(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap()
        .0 as u32
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().collect();
    if a.len() != 5 || !matches!(a[1].as_str(), "tule" | "llama" | "ggml-generate") {
        return Err(
            "usage: glm-backend-compare <tule|llama|ggml-generate> MODEL.gguf FIXTURE.json ROUNDS"
                .into(),
        );
    }
    let mode = &a[1];
    let path = &a[2];
    let f: Value = serde_json::from_slice(&fs::read(&a[3])?)?;
    let ids = |k: &str| -> Vec<u32> { serde_json::from_value(f[k].clone()).unwrap() };
    let prompt = ids("prompt_tokens");
    let cont = ids("continuation_tokens");
    assert!(
        prompt.len() > 1
            && prompt.len() <= 256
            && !cont.is_empty()
            && prompt.len() + cont.len() <= 4096
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build_global()?;
    let mut native = None;
    let mut ggml = None;
    let mut gpu = None;
    if mode == "tule" {
        let mut m = Model::load(Path::new(path))?;
        let g = Arc::new(GpuBackend::new_vulkan(None)?);
        m.set_gpu(g.clone());
        m.set_vulkan_memory_target(32u64 << 30)?;
        m.set_vulkan_full_with_shared(4096, None)?;
        assert_eq!(g.stats()?.host_weight_bytes, 0);
        native = Some(m);
        gpu = Some(g);
    } else {
        let m = unsafe {
            open_model(
                CString::new(path.as_str())?.as_ptr(),
                CString::new(env::var("GGML_PLUGIN_DIR")?)?.as_ptr(),
            )
        };
        if m.is_null() {
            return Err("llama model load failed".into());
        }
        ggml = Some(GgmlModel(m));
    }
    let mut results = vec![];
    for r in 0..a[4].parse()? {
        let mut s = match &native {
            Some(m) => Some(m.new_session(4096)?),
            None => None,
        };
        let mut l = if let Some(m) = &ggml {
            let p = unsafe { new_context(m.0) };
            if p.is_null() {
                return Err("context creation failed".into());
            }
            Some(GgmlSession(
                p,
                unsafe { llama_vocab_n_tokens(llama_model_get_vocab(m.0)) } as usize,
            ))
        } else {
            None
        };
        if mode == "ggml-generate" {
            let ctx = l.as_mut().unwrap();
            let vocab = unsafe { llama_model_get_vocab(ggml.as_ref().unwrap().0) };
            let mut tokens = prompt.iter().map(|v| *v as i32).collect::<Vec<_>>();
            let mut generated = Vec::new();
            let mut raw = Vec::new();
            let mut tmp = vec![0u8; 256];
            let started = Instant::now();
            let mut id = best(ctx.eval(&mut tokens, true)?) as i32;
            let first = started.elapsed().as_secs_f64();
            while !unsafe { llama_vocab_is_eog(vocab, id) } {
                if generated.len() == 2048 {
                    return Err("EOS missing".into());
                }
                let mut n = unsafe {
                    llama_token_to_piece(
                        vocab,
                        id,
                        tmp.as_mut_ptr().cast(),
                        tmp.len() as i32,
                        0,
                        true,
                    )
                };
                if n < 0 {
                    tmp.resize((-n) as usize, 0);
                    n = unsafe {
                        llama_token_to_piece(
                            vocab,
                            id,
                            tmp.as_mut_ptr().cast(),
                            tmp.len() as i32,
                            0,
                            true,
                        )
                    };
                }
                if n < 0 {
                    return Err("token detokenization failed".into());
                }
                raw.extend_from_slice(&tmp[..n as usize]);
                generated.push(id);
                id = best(ctx.eval(&mut [id], true)?) as i32;
            }
            let wall = started.elapsed().as_secs_f64();
            results.push(json!({"trial":r,"wall_s":wall,"first_s":first,"output":String::from_utf8(raw)?,"ids":generated,"stop_id":id}));
            continue;
        }
        let (last, prefix) = prompt.split_last().unwrap();
        let mut p: Vec<i32> = prefix.iter().map(|v| *v as i32).collect();
        let mut tops = Vec::with_capacity(cont.len() + 1);
        let mut times = Vec::with_capacity(cont.len());
        let t = Instant::now();
        let first = if let (Some(m), Some(s)) = (&native, s.as_mut()) {
            s.prefill_no_logits(m, prefix)?;
            s.eval(m, *last)?
        } else {
            let l = l.as_mut().unwrap();
            l.eval(&mut p, false)?;
            l.eval(&mut [*last as i32], true)?
        };
        tops.push(best(first));
        let prefill = t.elapsed().as_secs_f64();
        let before = gpu.as_ref().map(|g| g.stats().unwrap());
        for &v in &cont {
            let t = Instant::now();
            let row = if let (Some(m), Some(s)) = (&native, s.as_mut()) {
                s.eval(m, v)?
            } else {
                l.as_mut().unwrap().eval(&mut [v as i32], true)?
            };
            tops.push(best(row));
            times.push(t.elapsed().as_secs_f64());
        }
        let after = gpu.as_ref().map(|g| g.stats().unwrap());
        results.push(json!({"trial":r,"prefill_s":prefill,"step_s":times,"top1":tops,"before":before,"after":after}));
    }
    println!(
        "{}",
        json!({"mode":mode,"trials":results,"prompt_count":prompt.len(),"continuation_count":cont.len()})
    );
    Ok(())
}
