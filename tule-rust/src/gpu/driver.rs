//! Isolated native CUDA Driver/NVRTC and ROCm HIP/HIPRTC interfaces.
//!
//! The unsafe boundary is restricted to documented driver ABIs and launching
//! our checked, embedded kernels. No inference engine or BLAS library is loaded.
//! A mutex owns each context, and every entry binds that context to its calling
//! thread. Device buffers and modules are released before their context/library.
#![allow(unsafe_code)]
use super::{DeviceInfo, MatrixDescriptor, ResidentStats};
use crate::weight_source::WeightSource;
use libloading::Library;
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, c_uint, c_void, CString},
    io, ptr,
    sync::{Arc, Mutex},
};

type Handle = *mut c_void;
type Status = c_int;
type Init = unsafe extern "C" fn(c_uint) -> Status;
type DeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> Status;
type DeviceName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Status;
type ContextCreate = unsafe extern "C" fn(*mut Handle, c_uint, c_int) -> Status;
type ContextSet = unsafe extern "C" fn(Handle) -> Status;
type ContextDestroy = unsafe extern "C" fn(Handle) -> Status;
type Synchronize = unsafe extern "C" fn() -> Status;
type ModuleLoad = unsafe extern "C" fn(*mut Handle, *const c_void) -> Status;
type ModuleUnload = unsafe extern "C" fn(Handle) -> Status;
type FunctionGet = unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> Status;
type Launch = unsafe extern "C" fn(
    Handle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    Handle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> Status;
type CudaAlloc = unsafe extern "C" fn(*mut u64, usize) -> Status;
type CudaFree = unsafe extern "C" fn(u64) -> Status;
type CudaHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> Status;
type CudaDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> Status;
type HipAlloc = unsafe extern "C" fn(*mut Handle, usize) -> Status;
type HipFree = unsafe extern "C" fn(Handle) -> Status;
type HipHtoD = unsafe extern "C" fn(Handle, *const c_void, usize) -> Status;
type HipDtoH = unsafe extern "C" fn(*mut c_void, Handle, usize) -> Status;
type DeviceAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Status;
type DriverVersion = unsafe extern "C" fn(*mut c_int) -> Status;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverKind {
    Cuda,
    Rocm,
}
impl DriverKind {
    fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
        }
    }
}
fn error(operation: &str, status: Status) -> io::Error {
    io::Error::other(format!(
        "native GPU {operation} failed with driver status {status}"
    ))
}
fn check(operation: &str, status: Status) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(error(operation, status))
    }
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
fn load_library(names: &[&str]) -> io::Result<Library> {
    for name in names {
        // SAFETY: only an installed GPU driver's documented shared libraries are
        // loaded; handles remain owned until every copied function pointer drops.
        if let Ok(library) = unsafe { Library::new(name) } {
            return Ok(library);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "none of the required native GPU libraries could be loaded: {}",
            names.join(", ")
        ),
    ))
}
unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> io::Result<T> {
    // SAFETY: call sites supply the published CUDA/HIP ABI for this exact symbol.
    unsafe { library.get::<T>(name).map(|symbol| *symbol) }
        .map_err(|e| io::Error::other(format!("native GPU symbol unavailable: {e}")))
}
enum MemoryApi {
    Cuda {
        allocate: CudaAlloc,
        free: CudaFree,
        upload: CudaHtoD,
        readback: CudaDtoH,
    },
    Hip {
        allocate: HipAlloc,
        free: HipFree,
        upload: HipHtoD,
        readback: HipDtoH,
    },
}
struct Api {
    _library: Library,
    init: Init,
    device_get: DeviceGet,
    device_name: DeviceName,
    context_create: ContextCreate,
    context_set: ContextSet,
    context_destroy: ContextDestroy,
    synchronize: Synchronize,
    module_load: ModuleLoad,
    module_unload: ModuleUnload,
    function_get: FunctionGet,
    launch: Launch,
    memory: MemoryApi,
    cuda_attribute: Option<DeviceAttribute>,
    version: Option<DriverVersion>,
}
impl Api {
    fn load(kind: DriverKind) -> io::Result<Arc<Self>> {
        let library = match kind {
            DriverKind::Cuda => load_library(&["libcuda.so.1", "nvcuda.dll"]),
            DriverKind::Rocm => load_library(&[
                "libamdhip64.so",
                "libamdhip64.so.7",
                "libamdhip64.so.6",
                "amdhip64.dll",
            ]),
        }?;
        // SAFETY: these declarations match the CUDA Driver and HIP Module/Context
        // APIs. Their signatures differ for device pointers, handled separately.
        unsafe {
            let (
                init,
                device_get,
                device_name,
                context_create,
                context_set,
                context_destroy,
                synchronize,
                module_load,
                module_unload,
                function_get,
                launch,
                memory,
                cuda_attribute,
            ) = match kind {
                DriverKind::Cuda => (
                    symbol(&library, b"cuInit\0")?,
                    symbol(&library, b"cuDeviceGet\0")?,
                    symbol(&library, b"cuDeviceGetName\0")?,
                    symbol(&library, b"cuCtxCreate_v2\0")?,
                    symbol(&library, b"cuCtxSetCurrent\0")?,
                    symbol(&library, b"cuCtxDestroy_v2\0")?,
                    symbol(&library, b"cuCtxSynchronize\0")?,
                    symbol(&library, b"cuModuleLoadData\0")?,
                    symbol(&library, b"cuModuleUnload\0")?,
                    symbol(&library, b"cuModuleGetFunction\0")?,
                    symbol(&library, b"cuLaunchKernel\0")?,
                    MemoryApi::Cuda {
                        allocate: symbol(&library, b"cuMemAlloc_v2\0")?,
                        free: symbol(&library, b"cuMemFree_v2\0")?,
                        upload: symbol(&library, b"cuMemcpyHtoD_v2\0")?,
                        readback: symbol(&library, b"cuMemcpyDtoH_v2\0")?,
                    },
                    Some(symbol(&library, b"cuDeviceGetAttribute\0")?),
                ),
                DriverKind::Rocm => (
                    symbol(&library, b"hipInit\0")?,
                    symbol(&library, b"hipDeviceGet\0")?,
                    symbol(&library, b"hipDeviceGetName\0")?,
                    symbol(&library, b"hipCtxCreate\0")?,
                    symbol(&library, b"hipCtxSetCurrent\0")?,
                    symbol(&library, b"hipCtxDestroy\0")?,
                    symbol(&library, b"hipCtxSynchronize\0")?,
                    symbol(&library, b"hipModuleLoadData\0")?,
                    symbol(&library, b"hipModuleUnload\0")?,
                    symbol(&library, b"hipModuleGetFunction\0")?,
                    symbol(&library, b"hipModuleLaunchKernel\0")?,
                    MemoryApi::Hip {
                        allocate: symbol(&library, b"hipMalloc\0")?,
                        free: symbol(&library, b"hipFree\0")?,
                        upload: symbol(&library, b"hipMemcpyHtoD\0")?,
                        readback: symbol(&library, b"hipMemcpyDtoH\0")?,
                    },
                    None,
                ),
            };
            let version = symbol(
                &library,
                match kind {
                    DriverKind::Cuda => b"cuDriverGetVersion\0" as &[u8],
                    DriverKind::Rocm => b"hipDriverGetVersion\0" as &[u8],
                },
            )
            .ok();
            Ok(Arc::new(Self {
                _library: library,
                init,
                device_get,
                device_name,
                context_create,
                context_set,
                context_destroy,
                synchronize,
                module_load,
                module_unload,
                function_get,
                launch,
                memory,
                cuda_attribute,
                version,
            }))
        }
    }
    fn allocate(&self, bytes: usize) -> io::Result<u64> {
        // SAFETY: out parameters point to valid local handles of the exact ABI.
        unsafe {
            match self.memory {
                MemoryApi::Cuda { allocate, .. } => {
                    let mut pointer = 0;
                    check("CUDA allocation", allocate(&mut pointer, bytes))?;
                    Ok(pointer)
                }
                MemoryApi::Hip { allocate, .. } => {
                    let mut pointer = ptr::null_mut();
                    check("HIP allocation", allocate(&mut pointer, bytes))?;
                    Ok(pointer as usize as u64)
                }
            }
        }
    }
    fn free(&self, pointer: u64) {
        // SAFETY: all callers pass an allocation returned by this API/context.
        unsafe {
            match self.memory {
                MemoryApi::Cuda { free, .. } => {
                    let _ = free(pointer);
                }
                MemoryApi::Hip { free, .. } => {
                    let _ = free(pointer as usize as Handle);
                }
            }
        }
    }
    fn upload(&self, destination: u64, source: *const c_void, bytes: usize) -> io::Result<()> {
        // SAFETY: callers validate source length and destination allocation size;
        // these synchronous calls finish before the borrowed source can expire.
        unsafe {
            check(
                "host-to-device copy",
                match self.memory {
                    MemoryApi::Cuda { upload, .. } => upload(destination, source, bytes),
                    MemoryApi::Hip { upload, .. } => {
                        upload(destination as usize as Handle, source, bytes)
                    }
                },
            )
        }
    }
    fn readback(&self, destination: *mut c_void, source: u64, bytes: usize) -> io::Result<()> {
        // SAFETY: callers provide a live, exclusive host slice of at least bytes.
        unsafe {
            check(
                "device-to-host copy",
                match self.memory {
                    MemoryApi::Cuda { readback, .. } => readback(destination, source, bytes),
                    MemoryApi::Hip { readback, .. } => {
                        readback(destination, source as usize as Handle, bytes)
                    }
                },
            )
        }
    }
}
struct Context {
    api: Arc<Api>,
    handle: Handle,
}
impl Context {
    fn bind(&self) -> io::Result<()> {
        // SAFETY: the owned context is live and calls are serialized by Inner.
        check("context bind", unsafe {
            (self.api.context_set)(self.handle)
        })
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: buffers/modules are destroyed by Inner before the context drops.
        unsafe {
            let _ = (self.api.context_destroy)(self.handle);
        }
    }
}

type ProgramCreate = unsafe extern "C" fn(
    *mut Handle,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> Status;
type ProgramCompile = unsafe extern "C" fn(Handle, c_int, *const *const c_char) -> Status;
type ProgramSize = unsafe extern "C" fn(Handle, *mut usize) -> Status;
type ProgramRead = unsafe extern "C" fn(Handle, *mut c_char) -> Status;
type ProgramDestroy = unsafe extern "C" fn(*mut Handle) -> Status;
struct Rtc {
    _library: Library,
    create: ProgramCreate,
    compile: ProgramCompile,
    code_size: ProgramSize,
    code: ProgramRead,
    log_size: ProgramSize,
    log: ProgramRead,
    destroy: ProgramDestroy,
}
impl Rtc {
    fn load(kind: DriverKind) -> io::Result<Self> {
        let library = match kind {
            DriverKind::Cuda => load_library(&[
                "libnvrtc.so",
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "libnvrtc.so.11.2",
                "nvrtc64_130_0.dll",
                "nvrtc64_120_0.dll",
                "nvrtc64_112_0.dll",
            ]),
            DriverKind::Rocm => load_library(&[
                "libhiprtc.so",
                "libhiprtc.so.7",
                "libhiprtc.so.6",
                "hiprtc.dll",
            ]),
        }?;
        // SAFETY: NVRTC/HIPRTC have the same program API ABI; code retrieval
        // symbols deliberately differ (PTX text versus native AMD code object).
        unsafe {
            let names: [&[u8]; 8] = match kind {
                DriverKind::Cuda => [
                    b"nvrtcCreateProgram\0",
                    b"nvrtcCompileProgram\0",
                    b"nvrtcGetPTXSize\0",
                    b"nvrtcGetPTX\0",
                    b"nvrtcGetProgramLogSize\0",
                    b"nvrtcGetProgramLog\0",
                    b"nvrtcDestroyProgram\0",
                    b"unused\0",
                ],
                DriverKind::Rocm => [
                    b"hiprtcCreateProgram\0",
                    b"hiprtcCompileProgram\0",
                    b"hiprtcGetCodeSize\0",
                    b"hiprtcGetCode\0",
                    b"hiprtcGetProgramLogSize\0",
                    b"hiprtcGetProgramLog\0",
                    b"hiprtcDestroyProgram\0",
                    b"unused\0",
                ],
            };
            Ok(Self {
                create: symbol(&library, names[0])?,
                compile: symbol(&library, names[1])?,
                code_size: symbol(&library, names[2])?,
                code: symbol(&library, names[3])?,
                log_size: symbol(&library, names[4])?,
                log: symbol(&library, names[5])?,
                destroy: symbol(&library, names[6])?,
                _library: library,
            })
        }
    }
    fn compile(&self, options: &[String]) -> io::Result<Vec<u8>> {
        let source =
            CString::new(include_str!("quant_matmul.cu")).expect("embedded source has no NUL");
        let name = c"tuleelk_quant_matmul.cu";
        let options: Vec<CString> = options
            .iter()
            .map(|s| {
                CString::new(s.as_str()).map_err(|_| invalid("GPU compiler option contains NUL"))
            })
            .collect::<io::Result<_>>()?;
        let option_pointers: Vec<_> = options.iter().map(|s| s.as_ptr()).collect();
        let mut program = ptr::null_mut();
        // SAFETY: source/name/options remain live throughout the synchronous RTC
        // calls. There are no external headers or user supplied kernel strings.
        check("RTC program creation", unsafe {
            (self.create)(
                &mut program,
                source.as_ptr(),
                name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        })?;
        struct ProgramGuard<'a> {
            rtc: &'a Rtc,
            program: Handle,
        }
        impl Drop for ProgramGuard<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.rtc.destroy)(&mut self.program);
                }
            }
        }
        let guard = ProgramGuard { rtc: self, program };
        let status = unsafe {
            (self.compile)(
                guard.program,
                option_pointers.len() as c_int,
                option_pointers.as_ptr(),
            )
        };
        if status != 0 {
            let mut size = 0;
            let mut log = Vec::new();
            unsafe {
                if (self.log_size)(guard.program, &mut size) == 0 && size <= 16 * 1024 * 1024 {
                    log.resize(size, 0);
                    let _ = (self.log)(guard.program, log.as_mut_ptr().cast());
                }
            }
            return Err(io::Error::other(format!(
                "native GPU RTC compilation failed ({status}): {}",
                String::from_utf8_lossy(&log).trim_end_matches('\0')
            )));
        }
        let mut size = 0;
        check("RTC code size", unsafe {
            (self.code_size)(guard.program, &mut size)
        })?;
        if size == 0 || size > 256 * 1024 * 1024 {
            return Err(invalid("GPU compiler returned invalid code size"));
        }
        let mut code = vec![0u8; size];
        check("RTC code retrieval", unsafe {
            (self.code)(guard.program, code.as_mut_ptr().cast())
        })?;
        Ok(code)
    }
}

struct Matrix {
    pointer: u64,
    row_bytes: u32,
    bytes: u64,
    last_use: u64,
}
struct Workspace {
    input: u64,
    output: u64,
    input_bytes: usize,
    output_bytes: usize,
}
struct Inner {
    context: Context,
    module: Handle,
    matmul: Handle,
    matvec: Handle,
    matrices: HashMap<MatrixDescriptor, Matrix>,
    workspace: Option<Workspace>,
    source: Option<Arc<dyn WeightSource>>,
    stats: ResidentStats,
    clock: u64,
}
// SAFETY: driver handles are process-wide opaque values, never dereferenced by
// Rust. Inner is accessible only under the backend mutex, and binds its context
// to the current thread before every operation (including destruction).
unsafe impl Send for Inner {}
impl Drop for Inner {
    fn drop(&mut self) {
        if self.context.bind().is_ok() {
            let api = &self.context.api;
            for matrix in self.matrices.values() {
                api.free(matrix.pointer);
            }
            if let Some(workspace) = &self.workspace {
                api.free(workspace.input);
                api.free(workspace.output);
            }
            // SAFETY: all launches are synchronous before releasing this mutex.
            unsafe {
                let _ = (api.module_unload)(self.module);
            }
        }
    }
}

/// Actual CUDA or HIP provider, selected explicitly. Missing libraries/devices
/// produce an error; initialization never falls back to Vulkan or CPU.
pub struct DriverBackend {
    info: DeviceInfo,
    inner: Mutex<Inner>,
}
impl DriverBackend {
    pub fn new(kind: DriverKind, index: usize) -> io::Result<Self> {
        if cfg!(not(target_pointer_width = "64")) || index > c_int::MAX as usize {
            return Err(invalid(
                "native GPU drivers require a 64-bit host and valid device index",
            ));
        }
        let api = Api::load(kind)?;
        let mut device = 0;
        // SAFETY: validated out pointers and documented initialization sequence.
        unsafe {
            check("driver initialization", (api.init)(0))?;
            check(
                "device selection",
                (api.device_get)(&mut device, index as c_int),
            )?;
        }
        let mut name = [0u8; 256];
        check("device name", unsafe {
            (api.device_name)(name.as_mut_ptr().cast(), name.len() as c_int, device)
        })?;
        let mut handle = ptr::null_mut();
        check("context creation", unsafe {
            (api.context_create)(&mut handle, 0, device)
        })?;
        let context = Context {
            api: api.clone(),
            handle,
        };
        context.bind()?;
        let mut options = match kind {
            DriverKind::Cuda => vec!["--std=c++14".into(), "--fmad=false".into()],
            DriverKind::Rocm => vec!["-std=c++14".into(), "-ffp-contract=off".into()],
        };
        if let Some(attribute) = api.cuda_attribute {
            let (mut major, mut minor) = (0, 0);
            // CUDA's published compute-capability attributes are 75 and 76.
            unsafe {
                check("CUDA compute major", attribute(&mut major, 75, device))?;
                check("CUDA compute minor", attribute(&mut minor, 76, device))?;
            }
            options.push(format!("--gpu-architecture=compute_{major}{minor}"));
        }
        // HIPRTC automatically obtains the current device's architecture when
        // no --gpu-architecture is supplied (AMD HIPRTC programming guide).
        let code = Rtc::load(kind)?.compile(&options)?;
        let mut module = ptr::null_mut();
        check("module loading", unsafe {
            (api.module_load)(&mut module, code.as_ptr().cast())
        })?;
        let mut inner = Inner {
            context,
            module,
            matmul: ptr::null_mut(),
            matvec: ptr::null_mut(),
            matrices: HashMap::new(),
            workspace: None,
            source: None,
            stats: ResidentStats::default(),
            clock: 0,
        };
        unsafe {
            check(
                "GEMM kernel lookup",
                (api.function_get)(&mut inner.matmul, module, c"tuleelk_matmul".as_ptr()),
            )?;
            check(
                "matvec kernel lookup",
                (api.function_get)(&mut inner.matvec, module, c"tuleelk_matvec".as_ptr()),
            )?;
        }
        let end = name.iter().position(|v| *v == 0).unwrap_or(name.len());
        let mut version = 0;
        if let Some(get_version) = api.version {
            // SAFETY: version is a live integer out parameter.
            let _ = unsafe { get_version(&mut version) };
        }
        let info = DeviceInfo {
            name: String::from_utf8_lossy(&name[..end]).into_owned(),
            vendor: if kind == DriverKind::Cuda {
                0x10de
            } else {
                0x1002
            },
            device: 0,
            driver: format!("{} native driver + runtime compiler", kind.name()),
            driver_info: format!("driver API version {version}"),
            backend: kind.name(),
            device_type: "compute-device".into(),
            max_matrix_bytes: u32::MAX as u64,
        };
        Ok(Self {
            info,
            inner: Mutex::new(inner),
        })
    }
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn lock(&self) -> io::Result<std::sync::MutexGuard<'_, Inner>> {
        self.inner
            .lock()
            .map_err(|_| io::Error::other("native GPU driver execution lock poisoned"))
    }
    pub fn stats(&self) -> io::Result<ResidentStats> {
        Ok(self.lock()?.stats)
    }
    pub fn set_weight_budget(&self, bytes: Option<u64>) -> io::Result<()> {
        if bytes == Some(0) {
            return Err(invalid("GPU weight budget must be nonzero"));
        }
        let mut inner = self.lock()?;
        inner.context.bind()?;
        inner.stats.weight_budget_bytes = bytes;
        inner.evict_until(0);
        Ok(())
    }
    pub fn upload(&self, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>) -> io::Result<()> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.upload(matrix, &weights)
    }
    pub fn multiply(
        &self,
        matrix: MatrixDescriptor,
        weights: &Arc<impl WeightSource + 'static>,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        if batch == 0
            || matrix.width.checked_mul(batch) != Some(inputs.len())
            || matrix.height.checked_mul(batch) != Some(outputs.len())
            || batch > 65535
        {
            return Err(invalid(
                "native GPU matrix/batch shape or dispatch size invalid",
            ));
        }
        let input_bytes = inputs
            .len()
            .checked_mul(4)
            .ok_or_else(|| invalid("GPU input overflow"))?;
        let output_bytes = outputs
            .len()
            .checked_mul(4)
            .ok_or_else(|| invalid("GPU output overflow"))?;
        let mut inner = self.lock()?;
        let weights: Arc<dyn WeightSource> = weights.clone();
        inner.upload(matrix, &weights)?;
        inner.workspace(input_bytes, output_bytes)?;
        let api = &inner.context.api;
        let workspace = inner.workspace.as_ref().expect("workspace allocated");
        api.upload(workspace.input, inputs.as_ptr().cast(), input_bytes)?;
        let resident = inner.matrices.get(&matrix).expect("matrix uploaded");
        let use_matvec = batch <= 4;
        let mut weights_pointer = resident.pointer;
        let mut input_pointer = workspace.input;
        let mut output_pointer = workspace.output;
        let mut width = matrix.width as u32;
        let mut height = matrix.height as u32;
        let mut batch_u32 = batch as u32;
        let mut kind = matrix.kind;
        let mut row_bytes = resident.row_bytes;
        let mut parameters: [*mut c_void; 8] = [
            (&mut weights_pointer as *mut u64).cast(),
            (&mut input_pointer as *mut u64).cast(),
            (&mut output_pointer as *mut u64).cast(),
            (&mut width as *mut u32).cast(),
            (&mut height as *mut u32).cast(),
            (&mut batch_u32 as *mut u32).cast(),
            (&mut kind as *mut u32).cast(),
            (&mut row_bytes as *mut u32).cast(),
        ];
        // SAFETY: the embedded kernel's exact signature is three device pointers
        // and five u32s, in this order. All sizes, quant blocks and bounds were
        // validated; inputs/weights are read-only and output has exclusive device
        // ownership. The context/mutex and parameter locals outlive synchronization.
        unsafe {
            check(
                "kernel launch",
                (api.launch)(
                    if use_matvec {
                        inner.matvec
                    } else {
                        inner.matmul
                    },
                    height.div_ceil(if use_matvec { 4 } else { 16 }),
                    if use_matvec {
                        batch_u32
                    } else {
                        batch_u32.div_ceil(8)
                    },
                    1,
                    if use_matvec { 32 } else { 16 },
                    if use_matvec { 4 } else { 8 },
                    1,
                    0,
                    ptr::null_mut(),
                    parameters.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )?;
            check("kernel synchronization", (api.synchronize)())?;
        }
        let mut result = vec![0.0f32; outputs.len()];
        api.readback(result.as_mut_ptr().cast(), workspace.output, output_bytes)?;
        outputs.copy_from_slice(&result);
        inner.stats.dispatches += 1;
        inner.stats.readbacks += 1;
        inner.stats.activation_upload_bytes += input_bytes as u64;
        inner.stats.activation_readback_bytes += output_bytes as u64;
        Ok(())
    }
}
impl Inner {
    fn upload(&mut self, matrix: MatrixDescriptor, weights: &Arc<dyn WeightSource>) -> io::Result<()> {
        if matrix.width == 0
            || matrix.height == 0
            || matrix.width > u32::MAX as usize
            || matrix.height > u32::MAX as usize
        {
            return Err(invalid("GPU matrix dimensions invalid"));
        }
        let row_bytes = matrix.encoded_row_bytes()?;
        let bytes = row_bytes
            .checked_mul(matrix.height)
            .ok_or_else(|| invalid("GPU matrix size overflow"))?;
        if row_bytes > u32::MAX as usize || bytes > u32::MAX as usize {
            return Err(invalid("GPU encoded matrix exceeds kernel range"));
        }
        if self
            .source
            .as_ref()
            .is_some_and(|existing| !Arc::ptr_eq(existing, weights))
        {
            return Err(invalid(
                "GPU backend is already bound to different immutable model bytes",
            ));
        }
        self.context.bind()?;
        self.clock = self.clock.saturating_add(1);
        if let Some(resident) = self.matrices.get_mut(&matrix) {
            resident.last_use = self.clock;
            return Ok(());
        }
        if self
            .stats
            .weight_budget_bytes
            .is_some_and(|limit| bytes as u64 > limit)
        {
            return Err(invalid(
                "one encoded matrix exceeds the GPU weight-cache budget",
            ));
        }
        let raw = weights.read_range(matrix.offset, bytes)?;
        if raw.len() != bytes {
            return Err(invalid("GPU weight source returned a short matrix"));
        }
        self.evict_until(bytes as u64);
        let pointer = self.context.api.allocate(bytes)?;
        if let Err(error) = self.context.api.upload(pointer, raw.as_ptr().cast(), bytes) {
            self.context.api.free(pointer);
            return Err(error);
        }
        self.matrices.insert(
            matrix,
            Matrix {
                pointer,
                row_bytes: row_bytes as u32,
                bytes: bytes as u64,
                last_use: self.clock,
            },
        );
        self.source = Some(Arc::clone(weights));
        self.stats.weight_bytes += bytes as u64;
        self.stats.matrices = self.matrices.len();
        self.stats.uploads += 1;
        Ok(())
    }
    fn evict_until(&mut self, additional: u64) {
        let Some(limit) = self.stats.weight_budget_bytes else {
            return;
        };
        while self.stats.weight_bytes.saturating_add(additional) > limit {
            let Some(key) = self
                .matrices
                .iter()
                .min_by_key(|(_, matrix)| matrix.last_use)
                .map(|(key, _)| *key)
            else {
                break;
            };
            let removed = self.matrices.remove(&key).expect("existing LRU key");
            self.context.api.free(removed.pointer);
            self.stats.weight_bytes -= removed.bytes;
            self.stats.evictions += 1;
        }
        self.stats.matrices = self.matrices.len();
    }
    fn workspace(&mut self, input_bytes: usize, output_bytes: usize) -> io::Result<()> {
        if self
            .workspace
            .as_ref()
            .is_some_and(|w| w.input_bytes >= input_bytes && w.output_bytes >= output_bytes)
        {
            return Ok(());
        }
        let input_bytes = input_bytes.max(self.workspace.as_ref().map_or(0, |w| w.input_bytes));
        let output_bytes = output_bytes.max(self.workspace.as_ref().map_or(0, |w| w.output_bytes));
        let api = &self.context.api;
        let input = api.allocate(input_bytes)?;
        let output = match api.allocate(output_bytes) {
            Ok(p) => p,
            Err(e) => {
                api.free(input);
                return Err(e);
            }
        };
        if let Some(previous) = self.workspace.take() {
            api.free(previous.input);
            api.free(previous.output);
        }
        self.workspace = Some(Workspace {
            input,
            output,
            input_bytes,
            output_bytes,
        });
        self.stats.workspace_bytes = (input_bytes + output_bytes) as u64;
        Ok(())
    }
}
