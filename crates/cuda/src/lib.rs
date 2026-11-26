//! Minimal CUDA driver-API bindings, loaded at runtime from `libcuda.so.1`.
//!
//! Only what the engine needs: one primary context, device buffers, cubin modules and
//! kernel launches on the default stream.

use anyhow::{anyhow, bail, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::OnceLock;

type CuResult = i32;
type Ptr = *mut c_void;

#[allow(non_snake_case)]
struct Api {
    cuInit: unsafe extern "C" fn(u32) -> CuResult,
    cuDeviceGet: unsafe extern "C" fn(*mut i32, i32) -> CuResult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, i32, i32) -> CuResult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut i32, i32, i32) -> CuResult,
    cuDeviceTotalMem: unsafe extern "C" fn(*mut usize, i32) -> CuResult,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut Ptr, i32) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(Ptr) -> CuResult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    cuModuleLoadData: unsafe extern "C" fn(*mut Ptr, *const c_void) -> CuResult,
    cuModuleGetFunction: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> CuResult,
    cuFuncSetAttribute: unsafe extern "C" fn(Ptr, i32, i32) -> CuResult,
    cuFuncGetAttribute: unsafe extern "C" fn(*mut i32, i32, Ptr) -> CuResult,
    cuMemAlloc: unsafe extern "C" fn(*mut u64, usize) -> CuResult,
    cuMemFree: unsafe extern "C" fn(u64) -> CuResult,
    cuMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cuMemcpyHtoD: unsafe extern "C" fn(u64, *const c_void, usize) -> CuResult,
    cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, u64, usize) -> CuResult,
    cuMemcpyDtoD: unsafe extern "C" fn(u64, u64, usize) -> CuResult,
    cuMemsetD8: unsafe extern "C" fn(u64, u8, usize) -> CuResult,
    #[allow(clippy::type_complexity)]
    cuLaunchKernel:
        unsafe extern "C" fn(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr) -> CuResult,
    cuGetErrorName: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static API: OnceLock<Api> = OnceLock::new();

fn api() -> &'static Api {
    API.get().expect("quf_cuda::init was not called")
}

fn check(code: CuResult, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let mut name: *const c_char = std::ptr::null();
    unsafe { (api().cuGetErrorName)(code, &mut name) };
    let name = if name.is_null() {
        "unknown".to_string()
    } else {
        unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
    };
    bail!("{what} failed: {name} ({code})")
}

/// The device the process runs on. Created once by [`init`].
#[derive(Clone, Debug)]
pub struct Device {
    pub ordinal: i32,
    pub name: String,
    pub sm_count: u32,
    pub total_mem: usize,
}

/// Loads the driver, initialises it and makes device `ordinal`'s primary context current on
/// the calling thread. Every later call must come from that thread.
pub fn init(ordinal: i32) -> Result<Device> {
    if API.get().is_none() {
        let lib = unsafe { libloading::Library::new("libcuda.so.1") }
            .or_else(|_| unsafe { libloading::Library::new("libcuda.so") })
            .map_err(|e| anyhow!("cannot load libcuda: {e}"))?;
        let lib: &'static libloading::Library = Box::leak(Box::new(lib));
        macro_rules! sym {
            ($name:literal) => {
                *unsafe { lib.get($name) }.map_err(|e| anyhow!("missing CUDA symbol: {e}"))?
            };
        }
        let api = Api {
            cuInit: sym!(b"cuInit\0"),
            cuDeviceGet: sym!(b"cuDeviceGet\0"),
            cuDeviceGetName: sym!(b"cuDeviceGetName\0"),
            cuDeviceGetAttribute: sym!(b"cuDeviceGetAttribute\0"),
            cuDeviceTotalMem: sym!(b"cuDeviceTotalMem_v2\0"),
            cuDevicePrimaryCtxRetain: sym!(b"cuDevicePrimaryCtxRetain\0"),
            cuCtxSetCurrent: sym!(b"cuCtxSetCurrent\0"),
            cuCtxSynchronize: sym!(b"cuCtxSynchronize\0"),
            cuModuleLoadData: sym!(b"cuModuleLoadData\0"),
            cuModuleGetFunction: sym!(b"cuModuleGetFunction\0"),
            cuFuncSetAttribute: sym!(b"cuFuncSetAttribute\0"),
            cuFuncGetAttribute: sym!(b"cuFuncGetAttribute\0"),
            cuMemAlloc: sym!(b"cuMemAlloc_v2\0"),
            cuMemFree: sym!(b"cuMemFree_v2\0"),
            cuMemGetInfo: sym!(b"cuMemGetInfo_v2\0"),
            cuMemcpyHtoD: sym!(b"cuMemcpyHtoD_v2\0"),
            cuMemcpyDtoH: sym!(b"cuMemcpyDtoH_v2\0"),
            cuMemcpyDtoD: sym!(b"cuMemcpyDtoD_v2\0"),
            cuMemsetD8: sym!(b"cuMemsetD8_v2\0"),
            cuLaunchKernel: sym!(b"cuLaunchKernel\0"),
            cuGetErrorName: sym!(b"cuGetErrorName\0"),
        };
        let _ = API.set(api);
    }
    let a = api();
    unsafe {
        check((a.cuInit)(0), "cuInit")?;
        let mut dev = 0i32;
        check((a.cuDeviceGet)(&mut dev, ordinal), "cuDeviceGet")?;
        let mut name = [0 as c_char; 128];
        check((a.cuDeviceGetName)(name.as_mut_ptr(), 127, dev), "cuDeviceGetName")?;
        let mut sm = 0i32;
        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        check((a.cuDeviceGetAttribute)(&mut sm, 16, dev), "cuDeviceGetAttribute")?;
        let mut total = 0usize;
        check((a.cuDeviceTotalMem)(&mut total, dev), "cuDeviceTotalMem")?;
        let mut ctx: Ptr = std::ptr::null_mut();
        check((a.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
        check((a.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
        Ok(Device {
            ordinal,
            name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
            sm_count: sm as u32,
            total_mem: total,
        })
    }
}

/// Blocks until every launched kernel has finished.
pub fn synchronize() -> Result<()> {
    check(unsafe { (api().cuCtxSynchronize)() }, "cuCtxSynchronize")
}

/// `(free, total)` device memory in bytes.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { (api().cuMemGetInfo)(&mut free, &mut total) }, "cuMemGetInfo")?;
    Ok((free, total))
}

/// An owned device allocation.
pub struct DevBuf {
    ptr: u64,
    bytes: usize,
}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = 0u64;
        check(unsafe { (api().cuMemAlloc)(&mut ptr, bytes.max(16)) }, "cuMemAlloc")?;
        Ok(Self { ptr, bytes })
    }

    pub fn zeroed(bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        buf.zero()?;
        Ok(buf)
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let buf = Self::alloc(std::mem::size_of_val(data))?;
        buf.write(0, data)?;
        Ok(buf)
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn zero(&self) -> Result<()> {
        check(unsafe { (api().cuMemsetD8)(self.ptr, 0, self.bytes) }, "cuMemsetD8")
    }

    /// Copies `data` to byte offset `offset` (synchronous).
    pub fn write<T: Copy>(&self, offset: usize, data: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(data);
        if offset + n > self.bytes {
            bail!("device write of {n} bytes at {offset} overflows a {} byte buffer", self.bytes);
        }
        if n == 0 {
            return Ok(());
        }
        check(
            unsafe { (api().cuMemcpyHtoD)(self.ptr + offset as u64, data.as_ptr() as *const c_void, n) },
            "cuMemcpyHtoD",
        )
    }

    /// Copies from byte offset `offset` into `out` (waits for pending kernels).
    pub fn read<T: Copy>(&self, offset: usize, out: &mut [T]) -> Result<()> {
        let n = std::mem::size_of_val(out);
        if offset + n > self.bytes {
            bail!("device read of {n} bytes at {offset} overflows a {} byte buffer", self.bytes);
        }
        if n == 0 {
            return Ok(());
        }
        check(
            unsafe { (api().cuMemcpyDtoH)(out.as_mut_ptr() as *mut c_void, self.ptr + offset as u64, n) },
            "cuMemcpyDtoH",
        )
    }

    pub fn copy_from(&self, src: &DevBuf, bytes: usize) -> Result<()> {
        if bytes > self.bytes || bytes > src.bytes {
            bail!("device copy of {bytes} bytes overflows");
        }
        check(unsafe { (api().cuMemcpyDtoD)(self.ptr, src.ptr, bytes) }, "cuMemcpyDtoD")
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if API.get().is_some() {
            unsafe { (api().cuMemFree)(self.ptr) };
        }
    }
}

/// A loaded cubin.
pub struct Module {
    handle: Ptr,
}

impl Module {
    pub fn load(image: &[u8]) -> Result<Self> {
        let mut handle: Ptr = std::ptr::null_mut();
        check(
            unsafe { (api().cuModuleLoadData)(&mut handle, image.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(Self { handle })
    }

    /// Looks up a kernel and allows it up to `max_smem` bytes of dynamic shared memory.
    pub fn function(&self, name: &str, max_smem: u32) -> Result<Func> {
        let cname = CString::new(name)?;
        let mut f: Ptr = std::ptr::null_mut();
        check(
            unsafe { (api().cuModuleGetFunction)(&mut f, self.handle, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        if max_smem > 48 * 1024 {
            // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            check(unsafe { (api().cuFuncSetAttribute)(f, 8, max_smem as i32) }, "cuFuncSetAttribute")?;
        }
        // CU_FUNC_ATTRIBUTE_NUM_REGS. An SM has 65536 registers, so a 1024-thread block can
        // only launch if the kernel needs at most 64 per thread.
        let mut regs = 0i32;
        check(unsafe { (api().cuFuncGetAttribute)(&mut regs, 4, f) }, "cuFuncGetAttribute")?;
        if std::env::var_os("QUF_VERBOSE").is_some() {
            eprintln!("  kernel {name}: {regs} registers per thread");
        }
        Ok(Func { f, name: name.to_string() })
    }
}

/// One kernel argument.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    P(u64),
    I(i32),
    F(f32),
}

pub struct Func {
    f: Ptr,
    name: String,
}

type ProfileTable = std::sync::Mutex<std::collections::HashMap<String, (f64, u64)>>;
static PROFILE: OnceLock<Option<ProfileTable>> = OnceLock::new();

fn profile() -> Option<&'static ProfileTable> {
    PROFILE.get_or_init(|| std::env::var_os("QUF_PROFILE").map(|_| Default::default())).as_ref()
}

/// With `QUF_PROFILE` set every launch is timed synchronously; this prints the totals.
pub fn profile_report() {
    let Some(table) = profile() else { return };
    let table = table.lock().unwrap();
    let mut rows: Vec<_> = table.iter().collect();
    rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    let total: f64 = rows.iter().map(|r| r.1 .0).sum();
    eprintln!("kernel profile ({:.1} ms total):", total * 1e3);
    for (name, (secs, calls)) in rows {
        eprintln!(
            "  {:>9.2} ms {:>5.1}% {:>8} calls {:>8.1} us/call  {name}",
            secs * 1e3,
            secs / total * 100.0,
            calls,
            secs * 1e6 / *calls as f64
        );
    }
}

/// Clears the profile (e.g. after warm-up).
pub fn profile_reset() {
    if let Some(table) = profile() {
        table.lock().unwrap().clear();
    }
}

impl Func {
    /// Enqueues the kernel on the default stream; returns without waiting for it.
    pub fn launch(&self, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let Some(table) = profile() else { return self.launch_raw(grid, block, smem, args) };
        synchronize()?;
        let start = std::time::Instant::now();
        self.launch_raw(grid, block, smem, args)?;
        synchronize()?;
        let secs = start.elapsed().as_secs_f64();
        let key = format!("{} grid {}x{} smem {}", self.name, grid.0, grid.1, smem);
        let mut table = table.lock().unwrap();
        let slot = table.entry(key).or_insert((0.0, 0));
        slot.0 += secs;
        slot.1 += 1;
        Ok(())
    }

    fn launch_raw(&self, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        // Experiment knob: one dynamic shared-memory size for every kernel that uses any.
        static UNIFORM: OnceLock<u32> = OnceLock::new();
        let uniform = *UNIFORM.get_or_init(|| std::env::var("QUF_SMEM").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        let smem = if smem > 0 && uniform > 0 { uniform.max(smem) } else { smem };
        // Experiment knob: `QUF_SKIP=a,b` drops launches of the named kernels, to measure
        // what each costs inside a real step (the output is garbage, the timing is not).
        static SKIP: OnceLock<Vec<String>> = OnceLock::new();
        let skip = SKIP.get_or_init(|| {
            std::env::var("QUF_SKIP").map(|v| v.split(',').map(str::to_string).collect()).unwrap_or_default()
        });
        if skip.iter().any(|n| *n == self.name) {
            return Ok(());
        }
        const MAX: usize = 32;
        assert!(args.len() <= MAX, "too many kernel arguments");
        let mut slots = [0u64; MAX];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); MAX];
        for (i, arg) in args.iter().enumerate() {
            slots[i] = match *arg {
                Arg::P(p) => p,
                Arg::I(v) => v as u32 as u64,
                Arg::F(v) => v.to_bits() as u64,
            };
        }
        for i in 0..args.len() {
            ptrs[i] = &mut slots[i] as *mut u64 as *mut c_void;
        }
        check(
            unsafe {
                (api().cuLaunchKernel)(
                    self.f,
                    grid.0,
                    grid.1,
                    1,
                    block,
                    1,
                    1,
                    smem,
                    std::ptr::null_mut(),
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            &format!("launch {}", self.name),
        )
    }
}
