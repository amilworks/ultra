//! Compiles programs while the page goes on.
//!
//! `createRenderPipeline` compiles on the thread of the browser that also draws the page, and
//! a new program takes up to half a second there. `createRenderPipelineAsync` compiles
//! elsewhere, but wgpu 31 has no way to it. So this one device gets a `createRenderPipeline`
//! of its own. wgpu calls it with a complete description, as always:
//!
//! - To begin, it hands the description to `createRenderPipelineAsync`. What it returns to
//!   wgpu is an empty object, and what wgpu makes of that is thrown away.
//! - When the program is there, wgpu is asked for the same pipeline once more, and gets it.
//!
//! All other calls go through to the browser. If a later wgpu calls something else, programs
//! are waited for as if this file did not exist.

use std::{cell::RefCell, collections::HashMap, fmt, mem, rc::Rc};

use js_sys::{Function, Object, Promise};
use lens_engine::Compiler;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{JsFuture, spawn_local};

#[wasm_bindgen]
extern "C" {
    /// A `GPUDevice`, as far as it is needed here.
    #[derive(Clone)]
    type Device;

    #[wasm_bindgen(method, js_name = createRenderPipelineAsync)]
    fn create_in_background(this: &Device, description: &JsValue) -> Promise;

    #[wasm_bindgen(method, getter, js_name = createRenderPipeline)]
    fn create(this: &Device) -> Function;

    #[wasm_bindgen(method, setter, js_name = createRenderPipeline)]
    fn set_create(this: &Device, create: &JsValue);
}

/// What the next call is for.
#[derive(Default)]
enum Call {
    /// The browser answers it.
    #[default]
    Plain,
    /// The program with this number is to be compiled in the background.
    Begin(usize),
    /// Here is the program.
    Finish(JsValue),
}

/// What became of a program that was begun.
enum Begun {
    Compiling,
    Finished(Result<JsValue, JsValue>),
}

#[derive(Default)]
struct Shared {
    call: Call,
    begun: HashMap<usize, Begun>,
}

/// See the [module](self).
pub(crate) struct BackgroundCompiler {
    /// Whether programs may be compiled that nobody needs yet.
    may_begin: bool,
    shared: Rc<RefCell<Shared>>,
    /// Lives as long as the device may call it.
    _create: Closure<dyn Fn(JsValue) -> Result<JsValue, JsValue>>,
}

impl fmt::Debug for BackgroundCompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BackgroundCompiler")
    }
}

impl BackgroundCompiler {
    /// For a `GPUDevice`.
    pub(crate) fn new(device: &JsValue, may_begin: bool) -> Self {
        let device: Device = device.clone().unchecked_into();
        let shared = Rc::<RefCell<Shared>>::default();
        let (plain, target, state) = (device.create(), device.clone(), Rc::clone(&shared));
        let create = Closure::<dyn Fn(JsValue) -> _>::new(move |description: JsValue| {
            let call = mem::take(&mut state.borrow_mut().call);
            match call {
                Call::Plain => plain.call1(&target, &description),
                Call::Begin(number) => {
                    let program = JsFuture::from(target.create_in_background(&description));
                    state.borrow_mut().begun.insert(number, Begun::Compiling);
                    let state = Rc::clone(&state);
                    spawn_local(async move {
                        let program = Begun::Finished(program.await);
                        state.borrow_mut().begun.insert(number, program);
                    });
                    Ok(Object::new().into())
                }
                Call::Finish(program) => Ok(program),
            }
        });
        device.set_create(create.as_ref());
        Self { may_begin, shared, _create: create }
    }

    /// Lets wgpu make a pipeline. Returns whether it asked the device in the way that is
    /// expected here.
    fn call(
        &self,
        call: Call,
        create: &dyn Fn() -> wgpu::RenderPipeline,
    ) -> (wgpu::RenderPipeline, bool) {
        self.shared.borrow_mut().call = call;
        let program = create();
        let left = mem::take(&mut self.shared.borrow_mut().call);
        (program, matches!(left, Call::Plain))
    }
}

impl Compiler for BackgroundCompiler {
    fn compile(
        &mut self,
        number: usize,
        create: &dyn Fn() -> wgpu::RenderPipeline,
    ) -> Option<wgpu::RenderPipeline> {
        let begun = self.shared.borrow_mut().begun.remove(&number);
        match begun {
            None => {
                let (program, is_begun) = self.call(Call::Begin(number), create);
                (!is_begun).then_some(program)
            }
            Some(Begun::Compiling) => {
                self.shared.borrow_mut().begun.insert(number, Begun::Compiling);
                None
            }
            Some(Begun::Finished(Ok(program))) => Some(self.call(Call::Finish(program), create).0),
            // The browser's own function says what is wrong, where everybody listens.
            Some(Begun::Finished(Err(_))) => Some(self.call(Call::Plain, create).0),
        }
    }

    fn is_waiting(&self) -> bool {
        false
    }

    fn may_begin(&self) -> bool {
        self.may_begin
    }

    fn begin(&mut self, number: usize, create: &dyn Fn() -> wgpu::RenderPipeline) -> bool {
        match self.shared.borrow().begun.get(&number) {
            Some(Begun::Compiling) => return true,
            Some(Begun::Finished(_)) => return false,
            None => {}
        }
        // If wgpu has asked for something else, this program was waited for. One is enough.
        (_, self.may_begin) = self.call(Call::Begin(number), create);
        self.may_begin
    }
}
