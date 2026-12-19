//! `SparseVecStorage::from_iter_lossy` of input with non-decreasing indices
//! holds no heap buffer other than the buffers of the indices and of the
//! values.
//!
//! The test measures the peak of the allocated bytes with a global allocator
//! that wraps the system allocator. It is the only test of this binary, so no
//! other test allocates while the measurement runs.
//!
//! The test measures the real allocator and is too slow in the Miri
//! interpreter, so Miri does not build this file.

#![cfg(not(miri))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use vectors::FromIteratorLossy;
use vectors::sparse::{SparseVec, SparseVector};

/// A system allocator that counts the live bytes and their peak.
struct PeakAllocator;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

impl PeakAllocator {
    fn grow(bytes: usize) {
        let live = LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;

        PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
    }

    fn shrink(bytes: usize) {
        LIVE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
}

// SAFETY: Every method forwards to `System` with the arguments that it
// received, so the contract of `GlobalAlloc` holds. The counters only
// observe the sizes.
unsafe impl GlobalAlloc for PeakAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller upholds the contract of `GlobalAlloc::alloc`.
        let pointer = unsafe { System.alloc(layout) };

        if !pointer.is_null() {
            Self::grow(layout.size());
        }

        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller upholds the contract of `GlobalAlloc::alloc_zeroed`.
        let pointer = unsafe { System.alloc_zeroed(layout) };

        if !pointer.is_null() {
            Self::grow(layout.size());
        }

        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: The caller upholds the contract of `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(pointer, layout) };

        Self::shrink(layout.size());
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: The caller upholds the contract of `GlobalAlloc::realloc`.
        let new_pointer = unsafe { System.realloc(pointer, layout, new_size) };

        if !new_pointer.is_null() {
            if new_size >= layout.size() {
                Self::grow(new_size - layout.size());
            } else {
                Self::shrink(layout.size() - new_size);
            }
        }

        new_pointer
    }
}

#[global_allocator]
static ALLOCATOR: PeakAllocator = PeakAllocator;

/// The number of pairs. It is a power of two, so a buffer that grows by
/// doubling ends with exactly this capacity.
const COUNT: usize = 1 << 20;

/// The size of one index and of one value together.
const ENTRY_BYTES: usize = size_of::<u32>() + size_of::<u64>();

/// The bytes that other code of the process can allocate during a
/// measurement.
const NOISE_BYTES: usize = 64 * 1024;

/// Returns the peak of the additional live bytes while `build` runs, and the
/// result of `build`.
///
/// The result stays alive until the function returns, so the caller drops it
/// outside of the measurement.
fn measure_peak<R>(build: impl FnOnce() -> R) -> (usize, R) {
    let baseline = LIVE_BYTES.load(Ordering::Relaxed);

    PEAK_BYTES.store(baseline, Ordering::Relaxed);

    let result = build();
    let peak = PEAK_BYTES.load(Ordering::Relaxed);

    (peak - baseline, result)
}

/// The pairs `(0, 1), (1, 2), ...` with a size hint that the caller chooses
/// through `hinted`. If `repeated` is `true`, each index occurs twice, so the
/// pairs are `(0, 1), (0, 2), (1, 3), (1, 4), ...`.
fn sorted_pairs(hinted: bool, repeated: bool) -> Box<dyn Iterator<Item = (u32, u64)>> {
    let divisor = if repeated { 2 } else { 1 };
    let pairs =
        (0..COUNT as u32).map(move |position| (position / divisor, u64::from(position) + 1));

    if hinted {
        // The iterator of a `Range` mapped has an exact size hint.
        Box::new(pairs)
    } else {
        // A filter has no lower bound, so the buffers grow by doubling.
        Box::new(pairs.filter(|_| true))
    }
}

#[test]
fn sorted_input_peaks_at_the_index_and_value_buffers() {
    // The boxed iterator is the only allocation that `sorted_pairs` makes, and
    // it is small against the buffers.
    let (hinted_peak, hinted) =
        measure_peak(|| SparseVec::<u32, u64>::from_iter_lossy(sorted_pairs(true, false)));

    assert_eq!(hinted.indices().len(), COUNT);
    assert_eq!(hinted.indices()[COUNT - 1], COUNT as u32 - 1);
    assert_eq!(hinted.values()[COUNT - 1], COUNT as u64);

    // An exact size hint reserves the exact size, so the peak is the two
    // buffers and nothing else.
    assert!(
        hinted_peak <= COUNT * ENTRY_BYTES + NOISE_BYTES,
        "peak of {hinted_peak} bytes for the buffers of {} bytes",
        COUNT * ENTRY_BYTES
    );

    drop(hinted);

    let (grown_peak, grown) =
        measure_peak(|| SparseVec::<u32, u64>::from_iter_lossy(sorted_pairs(false, false)));

    assert_eq!(grown.indices().len(), COUNT);
    assert_eq!(grown.indices()[COUNT - 1], COUNT as u32 - 1);
    assert_eq!(grown.values()[COUNT - 1], COUNT as u64);

    // A buffer that grows by doubling has at most twice the capacity that it
    // needs, so the two buffers together have at most twice their size.
    assert!(
        grown_peak <= 2 * COUNT * ENTRY_BYTES + NOISE_BYTES,
        "peak of {grown_peak} bytes for the buffers of {} bytes",
        COUNT * ENTRY_BYTES
    );

    drop(grown);

    // Input with repeated indices is still sorted, so it must not take the
    // path of the unsorted input, which needs a buffer of all pairs. The last
    // pair of each index is the one with the odd position.
    let (repeated_peak, repeated) =
        measure_peak(|| SparseVec::<u32, u64>::from_iter_lossy(sorted_pairs(true, true)));

    assert_eq!(repeated.indices().len(), COUNT / 2);
    assert_eq!(repeated.indices()[COUNT / 2 - 1], COUNT as u32 / 2 - 1);
    assert_eq!(repeated.values()[COUNT / 2 - 1], COUNT as u64);

    assert!(
        repeated_peak <= COUNT * ENTRY_BYTES + NOISE_BYTES,
        "peak of {repeated_peak} bytes for the buffers of {} bytes",
        COUNT * ENTRY_BYTES
    );
}
