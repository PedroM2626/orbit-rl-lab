//! Host memory the GPU can read at the same addresses: while an arena is entered, this
//! thread's allocations come from it, so a kernel can `Clone` what was built there.
use super::batch::Gpu;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Live arenas, so that freeing one of their pointers does nothing.
const SLOTS: usize = 64;
static STARTS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];
static ENDS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

thread_local! {
    static CURRENT: Cell<*mut Arena> = const { Cell::new(null_mut()) };
}

pub struct Arena {
    base: *mut u8,
    len: usize,
    used: usize,
    slot: usize,
    overflowed: bool,
    pinned: bool,
}
// The arena is only written while entered on one thread; afterwards it is read-only.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub fn new(len: usize) -> Result<Box<Self>, String> {
        let layout = Layout::from_size_align(len, 4096).map_err(|e| e.to_string())?;
        // SAFETY: the layout has a nonzero size.
        let base = unsafe { System.alloc_zeroed(layout) };
        if base.is_null() {
            return Err("out of host memory for a GPU arena".into());
        }
        Self::register(base, len, false).ok_or_else(|| {
            // SAFETY: just allocated with this layout.
            unsafe { System.dealloc(base, layout) };
            "too many GPU batches alive at once".into()
        })
    }
    /// An arena of page-locked memory, which the device reads and writes where it is.
    pub fn pinned(len: usize) -> Result<Box<Self>, String> {
        let gpu = Gpu::get()?;
        let mut base = null_mut();
        // SAFETY: the driver writes the address of `len` new bytes.
        gpu.with(|| unsafe { cu!(gpu, host_alloc(&mut base, len, 0)) })?;
        let base = base.cast::<u8>();
        // SAFETY: just allocated with this size.
        unsafe { base.write_bytes(0, len) };
        Self::register(base, len, true).ok_or_else(|| {
            // SAFETY: just allocated by the driver.
            let _ = gpu.with(|| unsafe { cu!(gpu, host_free(base.cast())) });
            "too many GPU batches alive at once".into()
        })
    }
    fn register(base: *mut u8, len: usize, pinned: bool) -> Option<Box<Self>> {
        let slot = (0..SLOTS).find(|&i| {
            STARTS[i]
                .compare_exchange(0, base as usize, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        })?;
        ENDS[slot].store(base as usize + len, Ordering::SeqCst);
        Some(Box::new(Self {
            base,
            len,
            used: 0,
            slot,
            overflowed: false,
            pinned,
        }))
    }
    pub fn base(&self) -> *mut u8 {
        self.base
    }
    pub fn used(&self) -> usize {
        self.used
    }
    pub fn len(&self) -> usize {
        self.len
    }
    /// Starts over; whatever was built inside must not be used any more.
    pub fn clear(&mut self) {
        self.used = 0;
        self.overflowed = false;
    }
    /// Whether an allocation was refused for lack of room (and went to the system).
    pub fn overflowed(&self) -> bool {
        self.overflowed
    }
    /// Runs `f` with this thread's allocations served from the arena.
    pub fn enter<R>(&mut self, f: impl FnOnce() -> R) -> R {
        struct Leave(*mut Arena);
        impl Drop for Leave {
            fn drop(&mut self) {
                CURRENT.with(|c| c.set(self.0));
            }
        }
        let _leave = Leave(CURRENT.with(|c| c.replace(self)));
        f()
    }
    /// Space for `layout`, or null when the arena is full.
    pub fn bump(&mut self, layout: Layout) -> *mut u8 {
        let at = (self.base as usize + self.used).next_multiple_of(layout.align().max(8));
        let end = at - self.base as usize + layout.size();
        if end > self.len {
            self.overflowed = true;
            return null_mut();
        }
        self.used = end;
        at as *mut u8
    }
}
impl Drop for Arena {
    /// Whatever was built inside must not be dropped after this.
    fn drop(&mut self) {
        ENDS[self.slot].store(0, Ordering::SeqCst);
        STARTS[self.slot].store(0, Ordering::SeqCst);
        if !self.pinned {
            // SAFETY: allocated in `new` with this layout.
            unsafe { System.dealloc(self.base, Layout::from_size_align_unchecked(self.len, 4096)) };
        } else if let Ok(gpu) = Gpu::get() {
            // SAFETY: allocated in `pinned` by the driver.
            let _ = gpu.with(|| unsafe { cu!(gpu, host_free(self.base.cast())) });
        }
    }
}

fn in_arena(p: *mut u8) -> bool {
    let p = p as usize;
    (0..SLOTS).any(|i| {
        let start = STARTS[i].load(Ordering::Relaxed);
        start != 0 && p >= start && p < ENDS[i].load(Ordering::Relaxed)
    })
}

struct ArenaOrSystem;
unsafe impl GlobalAlloc for ArenaOrSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        match CURRENT.try_with(Cell::get) {
            Ok(arena) if !arena.is_null() => {
                let p = (*arena).bump(layout);
                // A full arena must not abort the process; the builder checks for it.
                if p.is_null() {
                    System.alloc(layout)
                } else {
                    p
                }
            }
            _ => System.alloc(layout),
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if !in_arena(p) {
            System.dealloc(p, layout);
        }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let entered = CURRENT.try_with(Cell::get).is_ok_and(|a| !a.is_null());
        if !entered && !in_arena(p) {
            return System.realloc(p, layout, size);
        }
        let new = self.alloc(Layout::from_size_align_unchecked(size, layout.align()));
        if !new.is_null() {
            std::ptr::copy_nonoverlapping(p, new, layout.size().min(size));
            self.dealloc(p, layout);
        }
        new
    }
}
#[global_allocator]
static ALLOCATOR: ArenaOrSystem = ArenaOrSystem;
