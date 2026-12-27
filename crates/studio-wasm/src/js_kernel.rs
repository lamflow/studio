//! Dynamic JavaScript kernel registration for per-pipeline `pipelines/<slug>/kernels.mjs`.
//!
//! Bridges lazy-loaded JS kernels directly into `lmflow::Graph` via `KernelVTable`, allowing
//! custom JS kernels to interoperate seamlessly with compiled Rust kernels, `type: route`
//! metadata branching, `back_edges` cyclic loops, microsecond `node_stats`, and `DotView`.
//!
//! Safety guarantees:
//! - `StudioJsContext` wraps a raw `*mut Context` inside `Rc<Cell<*mut Context>>` cleared
//!   unconditionally by a RAII drop guard before the callback returns to `lmflow`.
//! - JS exceptions thrown inside callbacks are caught, recorded via `context.set_error`, and
//!   translated into `LMFLOW_ERR_KERNEL` rather than unwinding across FFI.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::rc::Rc;

use js_sys::{Array, Float32Array, Function, JSON, Object, Reflect, Uint8Array};
use lmflow::context::Context;
use lmflow::kernel::{KernelLanguage, KernelVTable};
use lmflow::metadata::MetadataValue;
use lmflow::status::code;
use lmflow::Packet;
use wasm_bindgen::prelude::*;

use crate::buffer::{
    audio_sample_rate, make_audio_pcm, make_gray, make_rgba, read_audio_pcm, read_gray, read_rgba,
};

struct JsKernelEntry {
    factory: Function,
}

struct JsKernelInstance {
    object: JsValue,
    initialize: Option<Function>,
    begin_run: Option<Function>,
    process: Function,
    end_run: Option<Function>,
    shutdown: Option<Function>,
}

thread_local! {
    static JS_KERNELS: RefCell<HashMap<String, JsKernelEntry>> = RefCell::new(HashMap::new());
    static JS_INSTANCES: RefCell<HashMap<usize, JsKernelInstance>> = RefCell::new(HashMap::new());
    static NEXT_INSTANCE_ID: Cell<usize> = const { Cell::new(1) };
}

struct PtrScopeGuard<T> {
    cell: Rc<Cell<*mut T>>,
}

impl<T> PtrScopeGuard<T> {
    fn new(ptr: *mut T) -> (Self, Rc<Cell<*mut T>>) {
        let cell = Rc::new(Cell::new(ptr));
        (
            Self {
                cell: Rc::clone(&cell),
            },
            cell,
        )
    }
}

impl<T> Drop for PtrScopeGuard<T> {
    fn drop(&mut self) {
        self.cell.set(std::ptr::null_mut());
    }
}

fn js_err(msg: impl AsRef<str>) -> JsValue {
    js_sys::Error::new(msg.as_ref()).into()
}

fn js_value_to_string(v: JsValue) -> String {
    if let Some(s) = v.as_string() {
        return s;
    }
    if let Ok(msg) = Reflect::get(&v, &JsValue::from_str("message")) {
        if let Some(s) = msg.as_string() {
            return s;
        }
    }
    js_sys::JsString::from(v)
        .as_string()
        .unwrap_or_else(|| "unknown JavaScript error".to_string())
}

fn metadata_to_js(pkt: &Packet) -> Result<JsValue, JsValue> {
    let json = serde_json::to_string(pkt.metadata()).unwrap_or_else(|_| "{}".to_string());
    JSON::parse(&json)
}

fn apply_js_metadata(pkt: &mut Packet, meta: &JsValue) -> Result<(), JsValue> {
    if meta.is_null() || meta.is_undefined() || !meta.is_object() {
        return Ok(());
    }
    let obj: &Object = meta.unchecked_ref();
    let keys = Object::keys(obj);
    for i in 0..keys.length() {
        let key_js = keys.get(i);
        let Some(key) = key_js.as_string() else {
            continue;
        };
        let val = Reflect::get(obj, &key_js)?;
        if let Some(b) = val.as_bool() {
            pkt.set_metadata(key, MetadataValue::Bool(b));
        } else if let Some(n) = val.as_f64() {
            if n.is_finite() {
                if n.fract() == 0.0 && n >= -9_007_199_254_740_991.0 && n <= 9_007_199_254_740_991.0
                {
                    pkt.set_metadata(key, MetadataValue::I64(n as i64));
                } else {
                    pkt.set_metadata(key, MetadataValue::F64(n));
                }
            }
        } else if let Some(s) = val.as_string() {
            pkt.set_metadata(key, MetadataValue::String(s));
        }
    }
    Ok(())
}

/// Callback-scoped execution context passed to custom JS kernels in `pipelines/<slug>/kernels.mjs`.
#[wasm_bindgen]
pub struct StudioJsContext {
    ptr: Rc<Cell<*mut Context>>,
}

impl StudioJsContext {
    fn ctx(&self) -> Result<&Context, JsValue> {
        let ptr = self.ptr.get();
        if ptr.is_null() {
            return Err(js_err(
                "StudioJsContext is only valid during the kernel callback",
            ));
        }
        Ok(unsafe { &*ptr })
    }

    fn with_ctx_mut<R>(&self, f: impl FnOnce(&mut Context) -> R) -> Result<R, JsValue> {
        let ptr = self.ptr.get();
        if ptr.is_null() {
            return Err(js_err(
                "StudioJsContext is only valid during the kernel callback",
            ));
        }
        Ok(f(unsafe { &mut *ptr }))
    }
}

#[wasm_bindgen]
impl StudioJsContext {
    #[wasm_bindgen(js_name = nodeName)]
    pub fn node_name(&self) -> Result<String, JsValue> {
        Ok(self.ctx()?.node_name.clone())
    }

    #[wasm_bindgen(js_name = kernelName)]
    pub fn kernel_name(&self) -> Result<String, JsValue> {
        Ok(self.ctx()?.kernel_name.clone())
    }

    #[wasm_bindgen(js_name = numInputs)]
    pub fn num_inputs(&self) -> Result<usize, JsValue> {
        Ok(self.ctx()?.in_ports.len())
    }

    #[wasm_bindgen(js_name = numOutputs)]
    pub fn num_outputs(&self) -> Result<usize, JsValue> {
        Ok(self.ctx()?.out_ports.len())
    }

    pub fn timestamp(&self) -> Result<f64, JsValue> {
        Ok(self.ctx()?.input_ts.0 as f64)
    }

    #[wasm_bindgen(js_name = inputIsEmpty)]
    pub fn input_is_empty(&self, idx: usize) -> Result<bool, JsValue> {
        Ok(self.ctx()?.input(idx).is_none())
    }

    /// Read an RGBA8 image packet from input port `idx` (default 0).
    /// Returns `{ data: Uint8Array, width, height, timestamp, meta }`.
    #[wasm_bindgen(js_name = readRgba)]
    pub fn read_rgba(&self, idx: Option<usize>) -> Result<JsValue, JsValue> {
        let port = idx.unwrap_or(0);
        let ctx = self.ctx()?;
        let pkt = ctx
            .input(port)
            .ok_or_else(|| js_err(format!("input port {port} is empty")))?;
        let (w, h, bytes) = read_rgba(pkt).map_err(|e| js_err(e.to_string()))?;

        let obj = Object::new();
        let arr = Uint8Array::from(bytes);
        let meta = metadata_to_js(pkt)?;
        Reflect::set(&obj, &JsValue::from_str("data"), &arr)?;
        Reflect::set(&obj, &JsValue::from_str("width"), &JsValue::from(w as u32))?;
        Reflect::set(&obj, &JsValue::from_str("height"), &JsValue::from(h as u32))?;
        Reflect::set(
            &obj,
            &JsValue::from_str("timestamp"),
            &JsValue::from(pkt.timestamp().0 as f64),
        )?;
        Reflect::set(&obj, &JsValue::from_str("meta"), &meta)?;
        Ok(obj.into())
    }

    /// Read a single-channel U8 grayscale/alpha packet from input port `idx` (default 0).
    /// Returns `{ data: Uint8Array, width, height, timestamp, meta }`.
    #[wasm_bindgen(js_name = readGray)]
    pub fn read_gray(&self, idx: Option<usize>) -> Result<JsValue, JsValue> {
        let port = idx.unwrap_or(0);
        let ctx = self.ctx()?;
        let pkt = ctx
            .input(port)
            .ok_or_else(|| js_err(format!("input port {port} is empty")))?;
        let (w, h, bytes) = read_gray(pkt).map_err(|e| js_err(e.to_string()))?;

        let obj = Object::new();
        let arr = Uint8Array::from(bytes);
        let meta = metadata_to_js(pkt)?;
        Reflect::set(&obj, &JsValue::from_str("data"), &arr)?;
        Reflect::set(&obj, &JsValue::from_str("width"), &JsValue::from(w as u32))?;
        Reflect::set(&obj, &JsValue::from_str("height"), &JsValue::from(h as u32))?;
        Reflect::set(
            &obj,
            &JsValue::from_str("timestamp"),
            &JsValue::from(pkt.timestamp().0 as f64),
        )?;
        Reflect::set(&obj, &JsValue::from_str("meta"), &meta)?;
        Ok(obj.into())
    }

    /// Emit an RGBA8 image packet on `outIdx` with optional metadata object `meta`.
    #[wasm_bindgen(js_name = emitRgba)]
    pub fn emit_rgba(
        &self,
        out_idx: usize,
        data: &[u8],
        width: u32,
        height: u32,
        meta: JsValue,
    ) -> Result<(), JsValue> {
        let ts = self.ctx()?.input_ts;
        let mut pkt =
            make_rgba(width as usize, height as usize, data).map_err(|e| js_err(e.to_string()))?;
        pkt = pkt.at(ts);
        apply_js_metadata(&mut pkt, &meta)?;
        self.with_ctx_mut(|c| c.emit(out_idx, pkt))?
            .map_err(|e| js_err(e.to_string()))
    }

    /// Emit a single-channel U8 grayscale/alpha packet on `outIdx` with optional metadata `meta`.
    #[wasm_bindgen(js_name = emitGray)]
    pub fn emit_gray(
        &self,
        out_idx: usize,
        data: &[u8],
        width: u32,
        height: u32,
        meta: JsValue,
    ) -> Result<(), JsValue> {
        let ts = self.ctx()?.input_ts;
        let mut pkt =
            make_gray(width as usize, height as usize, data).map_err(|e| js_err(e.to_string()))?;
        pkt = pkt.at(ts);
        apply_js_metadata(&mut pkt, &meta)?;
        self.with_ctx_mut(|c| c.emit(out_idx, pkt))?
            .map_err(|e| js_err(e.to_string()))
    }

    /// Read an F32 PCM audio packet from input port `idx` (default 0).
    /// Returns `{ data: Float32Array, channels, samples, sampleRate, timestamp, meta }`.
    #[wasm_bindgen(js_name = readAudio)]
    pub fn read_audio(&self, idx: Option<usize>) -> Result<JsValue, JsValue> {
        let port = idx.unwrap_or(0);
        let ctx = self.ctx()?;
        let pkt = ctx
            .input(port)
            .ok_or_else(|| js_err(format!("input port {port} is empty")))?;
        let (channels, samples, pcm) = read_audio_pcm(pkt).map_err(|e| js_err(e.to_string()))?;
        let sample_rate = audio_sample_rate(pkt, 24000);

        let obj = Object::new();
        let arr = Float32Array::from(pcm.as_slice());
        let meta = metadata_to_js(pkt)?;
        Reflect::set(&obj, &JsValue::from_str("data"), &arr)?;
        Reflect::set(
            &obj,
            &JsValue::from_str("channels"),
            &JsValue::from(channels as u32),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("samples"),
            &JsValue::from(samples as u32),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("sampleRate"),
            &JsValue::from(sample_rate),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("timestamp"),
            &JsValue::from(pkt.timestamp().0 as f64),
        )?;
        Reflect::set(&obj, &JsValue::from_str("meta"), &meta)?;
        Ok(obj.into())
    }

    /// Emit an F32 PCM audio packet on `outIdx` with sample rate and optional metadata object.
    #[wasm_bindgen(js_name = emitAudio)]
    pub fn emit_audio(
        &self,
        out_idx: usize,
        data: &[f32],
        channels: u32,
        samples: u32,
        sample_rate: u32,
        meta: JsValue,
    ) -> Result<(), JsValue> {
        let ts = self.ctx()?.input_ts;
        let mut pkt = make_audio_pcm(channels as usize, samples as usize, data)
            .map_err(|e| js_err(e.to_string()))?;
        pkt = pkt.at(ts);
        let sr = sample_rate.clamp(8000, 192000) as i64;
        pkt.set_metadata("sample_rate", MetadataValue::I64(sr));
        apply_js_metadata(&mut pkt, &meta)?;
        self.with_ctx_mut(|c| c.emit(out_idx, pkt))?
            .map_err(|e| js_err(e.to_string()))
    }

    /// Forward an input packet directly to an output port without copying pixels.
    pub fn forward(&self, in_idx: usize, out_idx: usize) -> Result<(), JsValue> {
        self.with_ctx_mut(|c| c.forward(in_idx, out_idx))?
            .map_err(|e| js_err(e.to_string()))
    }

    #[wasm_bindgen(js_name = hasOption)]
    pub fn has_option(&self, key: &str) -> Result<bool, JsValue> {
        Ok(self.ctx()?.options.has(key))
    }

    #[wasm_bindgen(js_name = optionNumber)]
    pub fn option_number(&self, key: &str, default_val: f64) -> Result<f64, JsValue> {
        Ok(self.ctx()?.options.f64(key).unwrap_or(default_val))
    }

    #[wasm_bindgen(js_name = optionString)]
    pub fn option_string(&self, key: &str, default_val: &str) -> Result<String, JsValue> {
        Ok(self
            .ctx()?
            .options
            .str(key)
            .unwrap_or(default_val)
            .to_string())
    }

    #[wasm_bindgen(js_name = optionBool)]
    pub fn option_bool(&self, key: &str, default_val: bool) -> Result<bool, JsValue> {
        Ok(self.ctx()?.options.bool(key).unwrap_or(default_val))
    }

    #[wasm_bindgen(js_name = optionsJson)]
    pub fn options_json(&self) -> Result<String, JsValue> {
        Ok(self.ctx()?.options.json().to_string())
    }

    pub fn options(&self) -> Result<JsValue, JsValue> {
        let raw = self.ctx()?.options.json();
        if raw.is_empty() || raw == "null" {
            return Ok(Object::new().into());
        }
        JSON::parse(raw)
    }

    #[wasm_bindgen(js_name = setError)]
    pub fn set_error(&self, msg: &str) -> Result<(), JsValue> {
        self.with_ctx_mut(|c| c.set_error(msg))
    }
}

fn get_optional_method(obj: &JsValue, name: &str) -> Result<Option<Function>, String> {
    let val = Reflect::get(obj, &JsValue::from_str(name))
        .map_err(|e| format!("failed reading method `{name}`: {}", js_value_to_string(e)))?;
    if val.is_undefined() || val.is_null() {
        return Ok(None);
    }
    val.dyn_into::<Function>()
        .map(Some)
        .map_err(|_| format!("kernel property `{name}` must be a function"))
}

unsafe extern "C" fn js_kernel_create(factory: *mut c_void) -> *mut c_void {
    if factory.is_null() {
        return std::ptr::null_mut();
    }
    let name = unsafe { &*(factory as *const String) };
    let factory_fn = JS_KERNELS.with(|map| map.borrow().get(name).map(|e| e.factory.clone()));
    let Some(factory_fn) = factory_fn else {
        return std::ptr::null_mut();
    };
    let Ok(inst_val) = factory_fn.call0(&JsValue::NULL) else {
        return std::ptr::null_mut();
    };
    if !inst_val.is_object() || inst_val.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(Some(process)) = get_optional_method(&inst_val, "process") else {
        return std::ptr::null_mut();
    };
    let Ok(initialize) = get_optional_method(&inst_val, "initialize") else {
        return std::ptr::null_mut();
    };
    let Ok(begin_run) = get_optional_method(&inst_val, "beginRun") else {
        return std::ptr::null_mut();
    };
    let Ok(end_run) = get_optional_method(&inst_val, "endRun") else {
        return std::ptr::null_mut();
    };
    let Ok(shutdown) = get_optional_method(&inst_val, "shutdown") else {
        return std::ptr::null_mut();
    };

    let id = NEXT_INSTANCE_ID.with(|next| {
        let current = next.get();
        next.set(current.wrapping_add(1).max(1));
        current
    });
    JS_INSTANCES.with(|map| {
        map.borrow_mut().insert(
            id,
            JsKernelInstance {
                object: inst_val,
                initialize,
                begin_run,
                process,
                end_run,
                shutdown,
            },
        );
    });
    id as *mut c_void
}

fn invoke_ctx_method(
    inst_ptr: *mut c_void,
    ctx_ptr: *mut c_void,
    pick: fn(&JsKernelInstance) -> Option<(JsValue, Function)>,
    extra_args: Option<(u32, Option<String>)>,
) -> i32 {
    if inst_ptr.is_null() || ctx_ptr.is_null() {
        return code::KERNEL;
    }
    let id = inst_ptr as usize;
    let target = JS_INSTANCES.with(|map| map.borrow().get(&id).and_then(pick));
    let Some((this_val, func)) = target else {
        return code::OK;
    };

    let (_guard, cell) = PtrScopeGuard::new(ctx_ptr as *mut Context);
    let handle = StudioJsContext { ptr: cell };
    let js_ctx = JsValue::from(handle);

    let call_result = match extra_args {
        None => func.call1(&this_val, &js_ctx),
        Some((term_kind, err_msg)) => {
            let js_err_val = match err_msg {
                Some(s) => JsValue::from_str(&s),
                None => JsValue::NULL,
            };
            func.call3(&this_val, &js_ctx, &JsValue::from(term_kind), &js_err_val)
        }
    };

    match call_result {
        Ok(_) => {
            let context = unsafe { &*(ctx_ptr as *const Context) };
            if context.error_msg.is_some() {
                code::KERNEL
            } else {
                code::OK
            }
        }
        Err(err) => {
            let context = unsafe { &mut *(ctx_ptr as *mut Context) };
            if context.error_msg.is_none() {
                context.set_error(&js_value_to_string(err));
            }
            code::KERNEL
        }
    }
}

unsafe extern "C" fn js_kernel_initialize(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.initialize.as_ref().map(|f| (i.object.clone(), f.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_begin_run(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.begin_run.as_ref().map(|f| (i.object.clone(), f.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_process(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| Some((i.object.clone(), i.process.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_end_run(
    inst: *mut c_void,
    ctx: *mut c_void,
    term_kind: u32,
    err: *const c_char,
) -> i32 {
    let err_msg = if err.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned(),
        )
    };
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.end_run.as_ref().map(|f| (i.object.clone(), f.clone())),
        Some((term_kind, err_msg)),
    )
}

unsafe extern "C" fn js_kernel_shutdown(inst: *mut c_void, ctx: *mut c_void) -> i32 {
    invoke_ctx_method(
        inst,
        ctx,
        |i| i.shutdown.as_ref().map(|f| (i.object.clone(), f.clone())),
        None,
    )
}

unsafe extern "C" fn js_kernel_destroy(inst: *mut c_void) {
    if inst.is_null() {
        return;
    }
    let id = inst as usize;
    JS_INSTANCES.with(|map| {
        map.borrow_mut().remove(&id);
    });
}

const JS_KERNEL_VTABLE: KernelVTable = KernelVTable {
    create: Some(js_kernel_create),
    get_contract: None,
    initialize: Some(js_kernel_initialize),
    begin_run: Some(js_kernel_begin_run),
    process: Some(js_kernel_process),
    end_run: Some(js_kernel_end_run),
    shutdown: Some(js_kernel_shutdown),
    destroy: Some(js_kernel_destroy),
};

/// Register (or hot-replace) a JavaScript kernel inside the global `lmflow` registry.
///
/// Built-in Rust kernels are registered first and cannot be shadowed by JS kernels.
/// `factory` must be a zero-arg function returning `{ process(ctx), initialize?(ctx), ... }`.
#[wasm_bindgen]
pub fn register_js_kernel(name: &str, factory: Function) -> Result<(), JsValue> {
    crate::register_all_kernels();
    if name.is_empty() {
        return Err(js_err("JS kernel name must not be empty"));
    }

    let already_js = JS_KERNELS.with(|map| map.borrow().contains_key(name));
    if already_js {
        JS_KERNELS.with(|map| {
            map.borrow_mut()
                .insert(name.to_string(), JsKernelEntry { factory });
        });
        return Ok(());
    }

    JS_KERNELS.with(|map| {
        map.borrow_mut()
            .insert(name.to_string(), JsKernelEntry { factory });
    });

    let leaked_name = Box::into_raw(Box::new(name.to_string()));
    let result = unsafe {
        lmflow::kernel::register_kernel(
            name,
            JS_KERNEL_VTABLE,
            leaked_name as *mut c_void,
            KernelLanguage::Unknown,
        )
    };
    if let Err(err) = result {
        unsafe { drop(Box::from_raw(leaked_name)) };
        JS_KERNELS.with(|map| {
            map.borrow_mut().remove(name);
        });
        return Err(js_err(format!(
            "cannot register JS kernel `{name}`: {err}"
        )));
    }
    Ok(())
}

/// Return all currently registered JS kernel names as a JSON string array.
#[wasm_bindgen]
pub fn list_js_kernels() -> String {
    let mut names: Vec<String> =
        JS_KERNELS.with(|map| map.borrow().keys().cloned().collect());
    names.sort();
    serde_json::to_string(&names).unwrap_or_else(|_| "[]".to_string())
}

/// Return all currently registered LMFlow kernel names (Rust + JS) as a JSON string array.
#[wasm_bindgen]
pub fn list_registered_kernels() -> String {
    crate::register_all_kernels();
    let names = lmflow::kernel::registered_names();
    serde_json::to_string(&names).unwrap_or_else(|_| "[]".to_string())
}

// Keep Array imported clean for future multi-port helpers
#[allow(dead_code)]
fn _keep_array(_: &Array) {}
