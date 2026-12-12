#![allow(dead_code)]

mod native_image16;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use native_image16::{NativeImage16Budget, NativeImageStorageKind};
use sha2::{Digest, Sha256};
use spirula_core::CancelToken;

struct CountingSystem;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Each method forwards the caller's arguments to the system allocator
// without changing their identity, lifetime, ownership, alignment, or size.
unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller supplies a valid layout for this allocation.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller supplies a valid layout for this allocation.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        REALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller supplies the original allocation and valid new size.
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller supplies the original allocation and layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem;

#[cfg(not(c01))]
fn execute(rgb: Vec<[f32; 3]>, cancel: &CancelToken) -> Vec<[f32; 3]> {
    native_image16::prepare_render_rgb_for_native_loss(
        NativeImageStorageKind::Fp16Packed,
        rgb,
        NativeImage16Budget::default(),
        cancel,
    )
    .unwrap()
    .decoded
}

#[cfg(c01)]
fn execute(mut rgb: Vec<[f32; 3]>, cancel: &CancelToken) -> Vec<[f32; 3]> {
    native_image16::project_render_rgb_in_place(
        NativeImageStorageKind::Fp16Packed,
        &mut rgb,
        NativeImage16Budget::default(),
        cancel,
    )
    .unwrap();
    rgb
}

fn main() {
    let cancel = CancelToken::new();
    let pixels: Vec<[f32; 3]> = (0..979 * 546)
        .map(|index| {
            [index % 997, index % 691, index % 857].map(|value| value as f32 / 997.0)
        })
        .collect();
    println!("sample\tallocations\treallocations\telapsed_ns\tdecoded_sha256");
    for sample in 0..7 {
        let frame = pixels.clone();
        ALLOCATIONS.store(0, Ordering::Relaxed);
        REALLOCATIONS.store(0, Ordering::Relaxed);
        let started = Instant::now();
        let decoded = execute(frame, &cancel);
        let elapsed = started.elapsed().as_nanos();
        let allocations = ALLOCATIONS.load(Ordering::Relaxed);
        let reallocations = REALLOCATIONS.load(Ordering::Relaxed);
        let mut hash = Sha256::new();
        for &value in decoded.as_flattened() {
            hash.update(value.to_bits().to_le_bytes());
        }
        println!("{sample}\t{allocations}\t{reallocations}\t{elapsed}\t{:x}", hash.finalize());
    }
}
