//! Who compiles programs, and who waits for that.

use std::fmt;

/// Compiles programs.
///
/// With wgpu the caller waits for the driver, up to a second for a program that it has never
/// seen. In a browser that would be the page. A host that knows a better way brings its own
/// compiler, see [`Renderer::with_compiler`](crate::Renderer::with_compiler).
pub trait Compiler: fmt::Debug {
    /// The program that `create` creates, or `None` while it is being compiled. The caller
    /// asks again with the same number until the program is there.
    fn compile(
        &mut self,
        number: usize,
        create: &dyn Fn() -> wgpu::RenderPipeline,
    ) -> Option<wgpu::RenderPipeline>;

    /// Whether [`compile`](Self::compile) returns only when the program is there.
    fn is_waiting(&self) -> bool;

    /// Whether programs that nobody needs yet may be [begun](Self::begin).
    fn may_begin(&self) -> bool {
        false
    }

    /// Begins a program that may be needed later, and returns whether it is on its way. What is
    /// wrong with it is heard when it is needed.
    fn begin(&mut self, _number: usize, _create: &dyn Fn() -> wgpu::RenderPipeline) -> bool {
        false
    }
}

/// Waits for the driver.
#[derive(Debug)]
pub(crate) struct Waiting;

impl Compiler for Waiting {
    fn compile(
        &mut self,
        _: usize,
        create: &dyn Fn() -> wgpu::RenderPipeline,
    ) -> Option<wgpu::RenderPipeline> {
        Some(create())
    }

    fn is_waiting(&self) -> bool {
        true
    }
}

/// How far the programs of a pass are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Preparation {
    /// They were there already.
    Ready,
    /// They are there now. That took a while.
    Compiled,
    /// They are being compiled. Ask again.
    Compiling,
}
