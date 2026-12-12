//! System memory signals (macOS sysctl) and the elastic budget controller.
//!
//! The controller treats the expert cache as the only elastic tier and steers
//! its byte budget with AIMD. On macOS the "available memory" level stays high
//! under pressure because the kernel compresses and swaps first, so
//! the primary congestion signal is the system swap-out rate (Mach VM
//! statistics): multiplicative decrease when swap-outs exceed a threshold (or
//! availability drops below a reserve, or pressure is critical), additive
//! increase after a quiet period with headroom. A guard aborts the run cleanly if the
//! system stays critical with the cache already at its floor, so an
//! experiment can never take the machine down.

use std::ffi::{c_char, c_int, c_void, CString};
use std::time::{Duration, Instant};

extern "C" {
    fn sysctlbyname(name: *const c_char, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> c_int;
}

fn sysctl_raw(name: &str, buf: &mut [u8]) -> Option<usize> {
    let c = CString::new(name).ok()?;
    let mut len = buf.len();
    let r = unsafe { sysctlbyname(c.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    (r == 0).then_some(len)
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let mut b = [0u8; 8];
    match sysctl_raw(name, &mut b)? {
        4 => Some(u32::from_le_bytes(b[..4].try_into().unwrap()) as u64),
        8 => Some(u64::from_le_bytes(b)),
        _ => None,
    }
}

#[repr(C)]
struct RUsage {
    utime: [i64; 2],
    stime: [i64; 2],
    v: [i64; 14],
}

extern "C" {
    fn getrusage(who: c_int, r: *mut RUsage) -> c_int;
}

/// Block input operations of this process (reads that reached the device;
/// page-cache hits do not count) and its peak resident bytes.
pub fn io_and_rss() -> (u64, u64) {
    let mut r = RUsage { utime: [0; 2], stime: [0; 2], v: [0; 14] };
    unsafe { getrusage(0, &mut r) };
    // v: maxrss, ixrss, idrss, isrss, minflt, majflt, nswap, inblock, ...
    (r.v[7] as u64, r.v[0] as u64)
}

/// Mach `vm_statistics64` (HOST_VM_INFO64), as laid out in <mach/vm_statistics.h>.
#[repr(C)]
#[derive(Default)]
struct VmStats64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
}

extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics64(host: u32, flavor: c_int, info: *mut c_int, count: *mut u32) -> c_int;
}

/// Cumulative system swap-out and compression counts, in bytes.
pub fn vm_counters() -> (u64, u64) {
    static HOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let host = *HOST.get_or_init(|| unsafe { mach_host_self() });
    let mut v = VmStats64::default();
    let mut count = (std::mem::size_of::<VmStats64>() / 4) as u32;
    let r = unsafe { host_statistics64(host, 4, (&mut v as *mut VmStats64).cast(), &mut count) };
    let page = sysctl_u64("hw.pagesize").unwrap_or(16384);
    if r != 0 {
        return (0, 0);
    }
    (v.swapouts * page, v.compressions * page)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Mem {
    /// Seconds since the sampler started.
    pub t: f64,
    /// Bytes the OS considers available (kern.memorystatus_level percent of RAM).
    pub avail: u64,
    /// 1 normal, 2 warning, 4 critical.
    pub pressure: u32,
    pub swap_free: u64,
    pub swap_total: u64,
    /// Cumulative system swap-out bytes (Mach VM statistics).
    pub swapout: u64,
}

pub fn memsize() -> u64 {
    sysctl_u64("hw.memsize").unwrap_or(0)
}

pub fn sample(t0: Instant) -> Mem {
    let level = sysctl_u64("kern.memorystatus_level").unwrap_or(100);
    let pressure = sysctl_u64("kern.memorystatus_vm_pressure_level").unwrap_or(1) as u32;
    // struct xsw_usage { u64 total; u64 avail; u64 used; u32 pagesize; bool encrypted; }
    let mut b = [0u8; 32];
    let (swap_total, swap_free) = match sysctl_raw("vm.swapusage", &mut b) {
        Some(n) if n >= 24 => (u64::from_le_bytes(b[..8].try_into().unwrap()), u64::from_le_bytes(b[8..16].try_into().unwrap())),
        _ => (0, u64::MAX),
    };
    Mem { t: t0.elapsed().as_secs_f64(), avail: memsize() / 100 * level, pressure, swap_free, swap_total, swapout: vm_counters().0 }
}

#[derive(Clone, Debug)]
pub struct Controller {
    /// Keep at least this much memory available to the rest of the system.
    pub reserve: u64,
    pub min: u64,
    pub max: u64,
    /// Additive increase per second of headroom.
    pub step: u64,
    /// Elastic (AIMD) or static budget (guard only).
    pub elastic: bool,
    /// Abort when critical this many consecutive ticks at the floor.
    pub abort_ticks: u32,
    /// Shrink when system swap-outs exceed this rate (bytes/s) over `window` s.
    pub swap_rate: u64,
}

/// Swap-rate window and the quiet period required before growing again.
const WINDOW_S: f64 = 2.0;
const QUIET_S: f64 = 10.0;

#[derive(Debug, PartialEq)]
pub enum Action {
    Keep,
    Set(u64),
    Abort(String),
}

pub struct State {
    critical: u32,
    last_increase: f64,
    last_decrease: f64,
    last_swap: f64,
    hist: std::collections::VecDeque<(f64, u64)>,
    /// Swap-out rate over the window, bytes/s (for the timeline).
    pub rate: f64,
}

impl Controller {
    pub fn state(&self) -> State {
        State { critical: 0, last_increase: 0.0, last_decrease: f64::NEG_INFINITY, last_swap: f64::NEG_INFINITY, hist: Default::default(), rate: 0.0 }
    }

    /// One control step given the current budget and a memory sample.
    pub fn step(&self, st: &mut State, cap: u64, m: &Mem) -> Action {
        let at_floor = cap <= self.min || !self.elastic;
        // swap_total == 0 means macOS has not created a swap file yet (e.g. after a reboot), not
        // that swap is exhausted; the pressure level still guards that state.
        let swap_low = m.swap_total > 0 && m.swap_free < (256 << 20);
        if m.pressure >= 4 || swap_low {
            st.critical += 1;
            if at_floor && st.critical >= self.abort_ticks {
                return Action::Abort(format!(
                    "memory critical for {} ticks (available {:.2} GB, swap free {:.2} GB); stopping before the system does",
                    st.critical,
                    m.avail as f64 / 1e9,
                    m.swap_free as f64 / 1e9
                ));
            }
        } else {
            st.critical = 0;
        }
        // Swap-out rate over the last WINDOW_S seconds.
        st.hist.push_back((m.t, m.swapout));
        while st.hist.len() > 1 && m.t - st.hist[1].0 >= WINDOW_S {
            st.hist.pop_front();
        }
        let (t_old, s_old) = st.hist[0];
        st.rate = if m.t > t_old { m.swapout.saturating_sub(s_old) as f64 / (m.t - t_old) } else { 0.0 };
        let swapping = st.rate > self.swap_rate as f64;
        if st.rate > (self.swap_rate / 8) as f64 {
            st.last_swap = m.t;
        }
        if !self.elastic {
            return Action::Keep;
        }
        // "Warning" pressure is the normal state of a busy laptop; swap-outs,
        // the available-bytes reserve and critical pressure shrink the budget.
        if swapping || m.avail < self.reserve || m.pressure >= 4 {
            st.last_increase = m.t;
            if m.t - st.last_decrease < 1.0 {
                return Action::Keep; // at most one multiplicative cut per second
            }
            st.last_decrease = m.t;
            // Multiplicative decrease, at least the availability deficit.
            let deficit = self.reserve.saturating_sub(m.avail);
            let cut = deficit.max(cap / 4);
            let new = cap.saturating_sub(cut).max(self.min);
            return if new < cap { Action::Set(new) } else { Action::Keep };
        }
        let headroom = m.avail.saturating_sub(self.reserve);
        let quiet = m.t - st.last_swap >= QUIET_S;
        if quiet && headroom > self.step && cap < self.max && m.t - st.last_increase >= 1.0 {
            st.last_increase = m.t;
            return Action::Set((cap + self.step.min(headroom / 2)).min(self.max));
        }
        Action::Keep
    }
}

/// Background sampler: applies the controller to a budget setter and records
/// a timeline `(t, avail, pressure, budget, cached, swapout bytes/s)`.
pub struct Monitor {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<Vec<[f64; 6]>>>,
}

impl Monitor {
    pub fn start<S, G>(ctl: Controller, period: Duration, set: S, get: G) -> Monitor
    where
        S: Fn(u64) + Send + 'static,
        G: Fn() -> (u64, u64) + Send + 'static,
    {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = stop.clone();
        let handle = std::thread::spawn(move || {
            let t0 = Instant::now();
            let mut st = ctl.state();
            let mut log = Vec::new();
            while !s2.load(std::sync::atomic::Ordering::Relaxed) {
                let m = sample(t0);
                let (cap, cached) = get();
                match ctl.step(&mut st, cap, &m) {
                    Action::Keep => {}
                    Action::Set(b) => set(b),
                    Action::Abort(msg) => {
                        eprintln!("\nmemory guard: {msg}");
                        std::process::exit(3);
                    }
                }
                log.push([m.t, m.avail as f64, m.pressure as f64, get().0 as f64, cached as f64, st.rate]);
                std::thread::sleep(period);
            }
            log
        });
        Monitor { stop, handle: Some(handle) }
    }

    pub fn finish(mut self) -> Vec<[f64; 6]> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.handle.take().map(|h| h.join().unwrap_or_default()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(t: f64, avail_gb: f64, pressure: u32) -> Mem {
        Mem { t, avail: (avail_gb * 1e9) as u64, pressure, swap_free: 1 << 30, swap_total: 1 << 30, swapout: 0 }
    }

    #[test]
    fn aimd_shrinks_fast_grows_slow_and_aborts_at_floor() {
        let g = 1_000_000_000u64;
        let c = Controller { reserve: 2 * g, min: g / 4, max: 4 * g, step: g / 8, elastic: true, abort_ticks: 3, swap_rate: 8 << 20 };
        let mut st = c.state();
        // Deficit of 1 GB from a 3 GB budget: cut by max(1 GB, 0.75 GB).
        assert_eq!(c.step(&mut st, 3 * g, &m(0.0, 1.0, 1)), Action::Set(2 * g));
        // Headroom: +step, at most once per second.
        assert_eq!(c.step(&mut st, 2 * g, &m(0.5, 5.0, 1)), Action::Keep);
        assert_eq!(c.step(&mut st, 2 * g, &m(1.5, 5.0, 1)), Action::Set(2 * g + g / 8));
        // Critical at the floor for 3 ticks aborts.
        let mut st = c.state();
        assert!(matches!(c.step(&mut st, g / 4, &m(0.0, 0.1, 4)), Action::Keep));
        assert!(matches!(c.step(&mut st, g / 4, &m(0.1, 0.1, 4)), Action::Keep));
        assert!(matches!(c.step(&mut st, g / 4, &m(0.2, 0.1, 4)), Action::Abort(_)));
    }

    #[test]
    fn swapout_rate_shrinks_once_per_second_and_growth_waits_for_quiet() {
        let g = 1_000_000_000u64;
        let c = Controller { reserve: 2 * g, min: g / 4, max: 4 * g, step: g / 8, elastic: true, abort_ticks: 3, swap_rate: 8 << 20 };
        let mut st = c.state();
        let at = |t: f64, so_mb: u64| Mem { swapout: so_mb << 20, ..m(t, 10.0, 1) };
        assert_eq!(c.step(&mut st, 4 * g, &at(0.0, 0)), Action::Keep); // headroom, but t - last_increase < 1
        // 40 MB of swap-out in 1 s (> 8 MB/s): cut by a quarter.
        assert_eq!(c.step(&mut st, 4 * g, &at(1.0, 40)), Action::Set(3 * g));
        // Still swapping 0.25 s later: no second cut within a second.
        assert_eq!(c.step(&mut st, 3 * g, &at(1.25, 60)), Action::Keep);
        assert_eq!(c.step(&mut st, 3 * g, &at(2.0, 100)), Action::Set(3 * g - 3 * g / 4));
        // Swap stops; plenty of headroom, but growth waits for 10 s of quiet.
        assert_eq!(c.step(&mut st, 2 * g, &at(5.0, 100)), Action::Keep);
        assert_eq!(c.step(&mut st, 2 * g, &at(11.9, 100)), Action::Keep);
        assert_eq!(c.step(&mut st, 2 * g, &at(12.5, 100)), Action::Set(2 * g + g / 8));
    }

    #[test]
    fn vm_counters_are_monotonic() {
        let (a, _) = vm_counters();
        let (b, c) = vm_counters();
        eprintln!("swapouts {} pages, compressions {} pages", b / 16384, c / 16384);
        assert!(b >= a);
    }

    #[test]
    fn sample_reads_sysctls() {
        let s = sample(Instant::now());
        assert!(memsize() > 0 && s.avail <= memsize() && s.pressure >= 1);
    }
}
