//! A shared memory queue for communication between the host and the VM client.

use core::fmt::Debug;
use core::marker::PhantomData;

use crate::frame::command::CommandFrame;
use crate::frame::control::{Client, ControlFrame, Host};

/// A shared memory queue.
pub struct Queue<K> {
    queue_ptr: *mut u8,
    command_frame_base: *mut CommandFrame,
    read_index: u32,
    cached_current_pos: u32,
    /// Host-cached copy of `num_command_frames`, captured once at construction
    /// (before any test instruction can run). The authoritative value lives in
    /// the control frame in shared memory, which is guest-writable; we must never
    /// trust that copy for indexing or as a divisor after init.
    num_command_frames: u32,
    total_size: usize,
    _phantom: PhantomData<K>,
}

impl<K: Default> Debug for Queue<K> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Queue")
            .field("control", &self.control_frame())
            .field("command_frame_base", &self.command_frame_base)
            .field("read_index", &self.read_index)
            .field("total_size", &self.total_size)
            .finish()
    }
}

impl<K: Default> Queue<K> {
    /// Construct a queue over the shared-memory region at `queue_ptr`.
    ///
    /// Returns `None` when `num_command_frames` is 0, i.e. the shared memory was
    /// never set up correctly: every poll divides by this count, so a zero makes
    /// the queue unusable. Returning `None` rather than panicking lets each caller
    /// decide how to react — the host treats it as a fatal setup bug, while the VM
    /// client falls back to its self-benchmark path instead of aborting.
    ///
    /// # Safety
    /// You must ensure that queue_ptr is valid for the lifetime of the returned struct.
    pub unsafe fn new(queue_ptr: *mut u8, queue_byte_size: usize) -> Option<Queue<K>> {
        // Capture `num_command_frames` once, now, while the value in shared memory
        // is still the clean host-authored one (no test instruction has run yet).
        // It is cached for the lifetime of the queue; the guest-writable copy in
        // shared memory is never trusted again for indexing or as a divisor.
        let num_command_frames = unsafe { ControlFrame::<K>::new(queue_ptr).num_command_frames() };
        if num_command_frames == 0 {
            return None;
        }
        Some(Queue {
            queue_ptr,
            command_frame_base: (queue_ptr as *mut CommandFrame).wrapping_add(1),
            read_index: 0,
            cached_current_pos: 0,
            num_command_frames,
            total_size: queue_byte_size,
            _phantom: PhantomData,
        })
    }

    #[inline(always)]
    pub fn total_size(&self) -> usize {
        self.total_size
    }

    #[inline(always)]
    pub fn read_index(&self) -> u32 {
        self.read_index
    }

    /// The number of command frames, captured at construction. Use this instead
    /// of [`ControlFrame::num_command_frames`] for any indexing or modulo: the
    /// shared-memory copy is guest-writable and must not be trusted post-init.
    #[inline(always)]
    pub fn num_command_frames(&self) -> u32 {
        self.num_command_frames
    }

    #[inline]
    pub fn control_frame(&self) -> ControlFrame<'_, K> {
        unsafe {
            // SAFETY: `self.queue_ptr` must be a valid queue pointer for Self::new
            // SAFETY: The lifetime of the returned struct is less than or equal to the lifetime of self
            ControlFrame::new(self.queue_ptr)
        }
    }

    #[inline]
    pub fn command_frame(&mut self, index: usize) -> &mut CommandFrame {
        // Real assert (not debug_assert): this guards a raw-pointer `wrapping_add`
        // + deref, so it must hold in release builds too. The index always comes
        // from a value already wrapped by the cached `num_command_frames`, so this
        // is belt-and-suspenders that fails loud rather than reading out of bounds.
        assert!(index < self.num_command_frames as usize);
        unsafe { &mut *self.command_frame_base.wrapping_add(index) }
    }
}

impl<K: CurrentPos + Default> Queue<K> {
    #[inline]
    pub fn try_dequeue(&mut self) -> Option<&mut CommandFrame> {
        if self.request_available() {
            let frame_index = self.read_index as usize;
            self.read_index = (self.read_index + 1) % self.num_command_frames;
            let frame = self.command_frame(frame_index);
            Some(frame)
        } else {
            // No commands are ready to be read
            None
        }
    }

    #[inline(always)]
    pub fn request_available(&mut self) -> bool {
        if self.read_index != self.cached_current_pos {
            true
        } else {
            // Wrap the raw position against the trusted, cached frame count rather
            // than the guest-writable shared-memory copy.
            self.cached_current_pos = K::current_pos(&self.control_frame()) % self.num_command_frames;
            self.read_index != self.cached_current_pos
        }
    }
}

/// A trait that returns the current read position in the queue.
///
/// It is implemented separately for the [`Host`] and [`Client`].
pub trait CurrentPos: Sized {
    fn current_pos(control: &ControlFrame<Self>) -> u32;
}

impl CurrentPos for Host {
    #[inline(always)]
    fn current_pos(control: &ControlFrame<Self>) -> u32 {
        control.current_raw()
    }
}

impl CurrentPos for Client {
    #[inline(always)]
    fn current_pos(control: &ControlFrame<Self>) -> u32 {
        control.next_raw()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A page-aligned scratch buffer standing in for a shared-memory queue region.
    // Alignment matters: `Queue::new` reads a `ControlFrameData` (with u64 fields)
    // from the base pointer, which must be suitably aligned to avoid UB.
    #[repr(align(4096))]
    struct AlignedFrame([u8; 4096]);

    fn write_num_command_frames(frame: &mut AlignedFrame, value: u32) {
        unsafe {
            let ptr = frame.0.as_mut_ptr().add(ControlFrame::<Host>::NUM_CONTROL_FRAMES_OFFSET) as *mut u32;
            ptr.write(value);
        }
    }

    #[test]
    fn queue_new_rejects_zero_frames() {
        // A zeroed control frame has num_command_frames == 0: the shared memory
        // was never set up correctly, so construction must refuse rather than
        // leave a queue that divides by zero on the first poll. `None` lets the
        // caller decide how to react (the host aborts; the client self-benchmarks).
        let mut frame = AlignedFrame([0u8; 4096]);
        let q = unsafe { Queue::<Host>::new(frame.0.as_mut_ptr(), frame.0.len()) };
        assert!(q.is_none(), "Queue::new must reject a zero num_command_frames");
    }

    #[test]
    fn request_available_survives_guest_zeroing_frame_count() {
        let mut frame = AlignedFrame([0u8; 4096]);
        write_num_command_frames(&mut frame, 4);

        let mut q = unsafe { Queue::<Host>::new(frame.0.as_mut_ptr(), frame.0.len()) }
            .expect("Queue::new should succeed with a non-zero frame count");

        // Nothing has been enqueued: current == read_index == 0.
        assert!(!q.request_available());

        // Now simulate the guest (or a faulty CPU) corrupting the frame count in
        // shared memory to 0. The host must keep using its cached count and must
        // not divide by zero.
        write_num_command_frames(&mut frame, 0);
        assert!(!q.request_available());
        assert_eq!(q.num_command_frames(), 4);
    }
}
