//! How much the engine may use on this machine.

use lens_gpu::{Caps, Interface};
use lens_plan::{Limits, LoadLimits};
use serde::{Deserialize, Serialize};

/// What the host knows about the machine. All of it may be missing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Machine {
    /// Main memory in GB, as far as the browser tells.
    pub memory_gb: Option<f64>,
    /// Whether it is a phone or a tablet. Their GPU shares its memory with everything
    /// else, and the system ends pages that use too much.
    pub handheld: bool,
    /// Data workers.
    pub workers: usize,
}

const MIB: u64 = 1 << 20;

impl Machine {
    /// The limits to start with. A device that is lost for lack of memory is opened again
    /// with `retreat` one higher, which halves the memory.
    #[must_use]
    pub fn limits(&self, caps: &Caps, retreat: u32) -> Limits {
        let memory_gb = self.memory_gb.unwrap_or(8.0);
        let gpu = match (self.handheld, caps.software, caps.interface) {
            (true, ..) => 160,
            (_, true, _) => 256,
            // There is no warning before WebGL2 runs out of memory.
            (_, _, Interface::WebGl) => 384,
            _ if memory_gb < 8.0 => 384,
            _ if memory_gb >= 16.0 => 1024,
            _ => 512,
        };
        let gpu_bytes = ((gpu * MIB) >> retreat.min(4)).max(64 * MIB);
        let workers = self.workers.max(1);
        Limits {
            gpu_bytes,
            // An ordinary scan has as much, 300 images of 512 × 512 samples, and stays exact.
            slices_bytes: self.handheld.then_some(gpu_bytes),
            texture_edge: caps.cube_edge,
            cube_edge: 64,
            block_bytes: if self.handheld { 4 * MIB } else { 16 * MIB },
            loading: LoadLimits {
                // Enough to keep every worker busy while others wait for the network.
                jobs: (workers * 4).clamp(6, 24),
                bytes: if self.handheld { 32 * MIB } else { 128 * MIB },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(interface: Interface, software: bool) -> Caps {
        Caps {
            interface,
            software,
            texture_edge: 8192,
            cube_edge: 2048,
            canvas: None,
            name: String::new(),
        }
    }

    #[test]
    fn small_machines_get_less_and_every_retreat_halves() {
        let gpu =
            |machine: Machine, caps: Caps, retreat| machine.limits(&caps, retreat).gpu_bytes / MIB;
        let hardware = || caps(Interface::WebGpu, false);
        let desk = Machine { memory_gb: Some(8.0), workers: 6, ..Machine::default() };
        let phone = Machine { handheld: true, memory_gb: Some(4.0), workers: 2 };
        assert_eq!(gpu(desk, hardware(), 0), 512);
        assert_eq!(gpu(phone, hardware(), 0), 160);
        assert_eq!(gpu(desk, caps(Interface::WebGl, false), 0), 384);
        assert_eq!(gpu(desk, caps(Interface::WebGpu, true), 0), 256);
        assert_eq!(gpu(desk, hardware(), 1), 256);
        assert_eq!(gpu(phone, hardware(), 9), 64, "a slice needs this much");
        assert_eq!(Machine::default().limits(&hardware(), 0).loading.jobs, 6);
        let blocks = |machine: Machine| {
            let limits = machine.limits(&hardware(), 0);
            (limits.block_bytes / MIB, limits.loading.bytes / MIB)
        };
        assert_eq!((blocks(desk), blocks(phone)), ((16, 128), (4, 32)));
    }

    #[test]
    fn only_a_phone_loads_less_for_slices() {
        let slices = |handheld, retreat| {
            let machine = Machine { handheld, ..Machine::default() };
            machine.limits(&caps(Interface::WebGpu, false), retreat).slices_bytes
        };
        let phone = [0, 1].map(|retreat| slices(true, retreat));
        assert_eq!((slices(false, 0), phone), (None, [Some(160 * MIB), Some(80 * MIB)]));
    }

    #[test]
    fn the_host_may_leave_everything_out() {
        assert_eq!(serde_json::from_str::<Machine>("{}").unwrap(), Machine::default());
    }
}
