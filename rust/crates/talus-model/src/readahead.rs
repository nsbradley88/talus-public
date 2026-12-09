//! Read-ahead ring for streamed weights (model-agnostic: file segments in, pinned host slots out).
//!
//! A background thread reads queued jobs (each a list of file segments, concatenated) into a ring of `n` pinned host
//! slots, strictly in submission order, so host reads overlap GPU work instead of alternating with it. The consumer
//! takes job ids in the same order, enqueues its async H2D copy and releases the slot with the stream: the ring
//! records a HIP event there and the reader waits on that event before it overwrites the slot. Job k always lives in
//! slot k % n. Used by the DS41 prefill expert streamer (TALUS_DS_PF_OVL); nothing in here knows about experts.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use talus_core_api::{CoreError, Result};

use crate::glm::ffi::{ckh, hipStream_t, host_alloc_pinned, host_free};

/// One contiguous file range (index into the ring's file list).
#[derive(Clone, Debug)]
pub struct Seg {
    pub file: usize,
    pub off: u64,
    pub len: usize,
}

struct Ptr(*mut c_void);
// SAFETY: pinned host allocations / HIP events owned by the ring; access is serialized by the job protocol.
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

struct St {
    /// jobs not yet started by the reader, with their ids
    queue: VecDeque<(u64, Vec<Seg>)>,
    /// ids < filled are readable (or failed: err)
    filled: u64,
    /// ids < released are free again (their event, if any, still gates reuse)
    released: u64,
    /// next id to hand out
    next: u64,
    /// slot i has an event recorded that the reader must wait for
    recorded: Vec<bool>,
    /// the reader is between taking a job and publishing it
    busy: bool,
    err: Option<String>,
    quit: bool,
}

struct Shared {
    st: Mutex<St>,
    cv: Condvar,
    slots: Vec<Ptr>,
    events: Vec<Ptr>,
    cap: usize,
}

pub struct ReadAhead {
    sh: Arc<Shared>,
    th: Option<JoinHandle<()>>,
}

fn io_err(m: String) -> CoreError {
    CoreError::IoError { message: m }
}

impl ReadAhead {
    /// `n` slots of `cap` bytes each; `threads` parallel preads per job.
    pub fn new(files: Vec<File>, n: usize, cap: usize, threads: usize) -> Result<ReadAhead> {
        let n = n.max(2);
        let mut slots = Vec::with_capacity(n);
        let mut events = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(Ptr(host_alloc_pinned(cap.max(64))?));
            let mut ev: hip_sys::hipEvent_t = std::ptr::null_mut();
            // SAFETY: out-pointer valid.
            ckh(
                unsafe {
                    hip_sys::hipEventCreateWithFlags(&mut ev, hip_sys::hipEventDisableTiming)
                },
                "hipEventCreateWithFlags",
            )?;
            events.push(Ptr(ev.cast()));
        }
        let sh = Arc::new(Shared {
            st: Mutex::new(St {
                queue: VecDeque::new(),
                filled: 0,
                released: 0,
                next: 0,
                recorded: vec![false; n],
                busy: false,
                err: None,
                quit: false,
            }),
            cv: Condvar::new(),
            slots,
            events,
            cap,
        });
        let sh2 = sh.clone();
        let threads = threads.max(1);
        let th = std::thread::Builder::new()
            .name("readahead".into())
            .spawn(move || reader(&sh2, &files, threads))
            .map_err(|e| io_err(format!("readahead thread: {e}")))?;
        Ok(ReadAhead { sh, th: Some(th) })
    }

    pub fn slots(&self) -> usize {
        self.sh.slots.len()
    }

    pub fn cap(&self) -> usize {
        self.sh.cap
    }

    /// Queue a job; returns its id. Total length must fit a slot.
    pub fn submit(&self, segs: Vec<Seg>) -> Result<u64> {
        let len: usize = segs.iter().map(|s| s.len).sum();
        if len > self.sh.cap {
            return Err(io_err(format!(
                "readahead: job of {len} B > slot {}",
                self.sh.cap
            )));
        }
        let mut st = self.sh.st.lock().unwrap();
        let id = st.next;
        st.next += 1;
        st.queue.push_back((id, segs));
        self.sh.cv.notify_all();
        Ok(id)
    }

    /// Block until job `id` (the oldest unreleased one) is read; returns its slot's host pointer.
    pub fn take(&self, id: u64) -> Result<*const c_void> {
        let mut st = self.sh.st.lock().unwrap();
        if id != st.released {
            return Err(io_err(format!(
                "readahead: take {id} out of order (expected {})",
                st.released
            )));
        }
        while st.filled <= id && st.err.is_none() {
            st = self.sh.cv.wait(st).unwrap();
        }
        if let Some(e) = &st.err {
            return Err(io_err(e.clone()));
        }
        Ok(self.sh.slots[(id % self.sh.slots.len() as u64) as usize].0)
    }

    /// Release job `id`'s slot. With `stream`, the slot is reused only after the work queued there so far (the copy
    /// out of it) has completed.
    pub fn release(&self, id: u64, stream: Option<hipStream_t>) -> Result<()> {
        let i = (id % self.sh.slots.len() as u64) as usize;
        if let Some(s) = stream {
            // SAFETY: event owned by the ring; stream valid.
            ckh(
                unsafe { hip_sys::hipEventRecord(self.sh.events[i].0.cast(), s) },
                "hipEventRecord",
            )?;
        }
        let mut st = self.sh.st.lock().unwrap();
        if id != st.released {
            return Err(io_err(format!("readahead: release {id} out of order")));
        }
        if stream.is_some() {
            st.recorded[i] = true;
        }
        st.released += 1;
        self.sh.cv.notify_all();
        Ok(())
    }

    /// Drop every queued / unreleased job (after an error mid-stream); the ring is empty afterwards.
    pub fn reset(&self) {
        let mut st = self.sh.st.lock().unwrap();
        st.queue.clear();
        while st.busy {
            st = self.sh.cv.wait(st).unwrap();
        }
        st.err = None;
        st.filled = st.next;
        st.released = st.next;
    }

    /// Jobs submitted but not yet released.
    pub fn pending(&self) -> u64 {
        let st = self.sh.st.lock().unwrap();
        st.next - st.released
    }
}

fn reader(sh: &Shared, files: &[File], threads: usize) {
    let n = sh.slots.len() as u64;
    loop {
        let (id, segs, wait_ev) = {
            let mut st = sh.st.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if let Some(&(id, _)) = st.queue.front() {
                    // job id reuses slot id % n once job id - n is released
                    if id < st.released + n {
                        break;
                    }
                }
                st = sh.cv.wait(st).unwrap();
            }
            let (id, segs) = st.queue.pop_front().unwrap();
            let i = (id % n) as usize;
            let w = std::mem::take(&mut st.recorded[i]);
            st.busy = true;
            (id, segs, w)
        };
        let i = (id % n) as usize;
        let mut res: std::result::Result<(), String> = Ok(());
        if wait_ev {
            // SAFETY: event owned by the ring.
            let rc = unsafe { hip_sys::hipEventSynchronize(sh.events[i].0.cast()) };
            if rc.0 != 0 {
                res = Err(format!("readahead: hipEventSynchronize {}", rc.0));
            }
        }
        if res.is_ok() {
            res = read_job(sh.slots[i].0, sh.cap, files, &segs, threads);
        }
        let mut st = sh.st.lock().unwrap();
        st.busy = false;
        // a reset while reading made this job void (filled already moved past it)
        if st.filled == id {
            match res {
                Ok(()) => st.filled = id + 1,
                Err(e) => st.err = Some(e),
            }
        }
        sh.cv.notify_all();
    }
}

fn read_job(
    dst: *mut c_void,
    cap: usize,
    files: &[File],
    segs: &[Seg],
    threads: usize,
) -> std::result::Result<(), String> {
    // SAFETY: the slot is owned by this job until it is published (see the protocol above).
    let buf = unsafe { std::slice::from_raw_parts_mut(dst.cast::<u8>(), cap) };
    let mut at = 0usize;
    for s in segs {
        let out = &mut buf[at..at + s.len];
        let f = files
            .get(s.file)
            .ok_or_else(|| format!("readahead: file {}", s.file))?;
        let step = s.len.div_ceil(threads).div_ceil(4096) * 4096;
        let mut errs = Vec::new();
        std::thread::scope(|sc| {
            let hs: Vec<_> = out
                .chunks_mut(step.max(4096))
                .enumerate()
                .map(|(pi, ch)| {
                    let off = s.off + (pi * step.max(4096)) as u64;
                    sc.spawn(move || f.read_exact_at(ch, off).map_err(|e| e.to_string()))
                })
                .collect();
            for h in hs {
                errs.push(
                    h.join()
                        .unwrap_or_else(|_| Err("read thread panicked".into())),
                );
            }
        });
        for e in errs {
            e.map_err(|e| format!("readahead: file {} @ {}: {e}", s.file, s.off))?;
        }
        at += s.len;
    }
    Ok(())
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        {
            let mut st = self.sh.st.lock().unwrap();
            st.quit = true;
            st.queue.clear();
            self.sh.cv.notify_all();
        }
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
        for (s, e) in self.sh.slots.iter().zip(&self.sh.events) {
            // SAFETY: owned; the reader has exited. Pending copies out of a slot must finish before it is freed.
            unsafe {
                let _ = hip_sys::hipEventSynchronize(e.0.cast());
                let _ = hip_sys::hipEventDestroy(e.0.cast());
            }
            host_free(s.0);
        }
    }
}
