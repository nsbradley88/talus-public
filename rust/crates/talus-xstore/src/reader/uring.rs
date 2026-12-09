//! Minimal io_uring backend over raw syscalls (x86_64 Linux): one SQ/CQ pair, IORING_OP_READ, no SQPOLL.
//! No external crates (the build VMs are offline). Fails at construction with the kernel's errno when io_uring
//! is unavailable (`kernel.io_uring_disabled`, seccomp), so [`super::open_best`] can fall back to pread.

use std::io;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU32, Ordering};

use super::Backend;

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;
const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;
const IORING_FEAT_SINGLE_MMAP: u32 = 1;
const IORING_ENTER_GETEVENTS: u32 = 1;
const IORING_OP_READ: u8 = 22;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct SqOff {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct CqOff {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Params {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: SqOff,
    cq_off: CqOff,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Sqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad2: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Cqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<Sqe>() == 64);
const _: () = assert!(std::mem::size_of::<Cqe>() == 16);
const _: () = assert!(std::mem::size_of::<Params>() == 120);

struct Map {
    ptr: *mut u8,
    len: usize,
}

impl Map {
    fn new(fd: RawFd, len: usize, off: libc::off_t) -> io::Result<Map> {
        // SAFETY: mapping the ring fd at the kernel-defined offsets; checked for MAP_FAILED.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                fd,
                off,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Map {
            ptr: p as *mut u8,
            len,
        })
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: unmapping our own mapping.
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

pub struct UringBackend {
    fd: RawFd,
    _sq_map: Map,
    _cq_map: Option<Map>,
    _sqe_map: Map,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_array: *mut u32,
    sqes: *mut Sqe,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const Cqe,
    to_submit: u32,
    local_tail: u32,
    entries: u32,
}

// SAFETY: the ring is owned by this value and used from one thread at a time.
unsafe impl Send for UringBackend {}

impl UringBackend {
    pub fn new(entries: u32) -> io::Result<Self> {
        let mut p = Params::default();
        // SAFETY: io_uring_setup fills `p`; returns an fd or -1.
        let fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries.next_power_of_two(),
                &mut p as *mut Params,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = fd as RawFd;
        let close_on_err = |e: io::Error| {
            // SAFETY: closing the fd we just opened.
            unsafe { libc::close(fd) };
            e
        };
        let sq_len = p.sq_off.array as usize + p.sq_entries as usize * 4;
        let cq_len = p.cq_off.cqes as usize + p.cq_entries as usize * std::mem::size_of::<Cqe>();
        let single = p.features & IORING_FEAT_SINGLE_MMAP != 0;
        let sq_map = Map::new(
            fd,
            if single { sq_len.max(cq_len) } else { sq_len },
            IORING_OFF_SQ_RING,
        )
        .map_err(close_on_err)?;
        let cq_map = if single {
            None
        } else {
            Some(Map::new(fd, cq_len, IORING_OFF_CQ_RING).map_err(close_on_err)?)
        };
        let sqe_map =
            Map::new(fd, p.sq_entries as usize * 64, IORING_OFF_SQES).map_err(close_on_err)?;
        let sq = sq_map.ptr;
        let cq = cq_map.as_ref().map(|m| m.ptr).unwrap_or(sq);
        // SAFETY: offsets come from the kernel and lie inside the mappings.
        unsafe {
            let sq_tail = sq.add(p.sq_off.tail as usize) as *const AtomicU32;
            Ok(UringBackend {
                fd,
                sq_tail,
                sq_mask: *(sq.add(p.sq_off.ring_mask as usize) as *const u32),
                sq_array: sq.add(p.sq_off.array as usize) as *mut u32,
                sqes: sqe_map.ptr as *mut Sqe,
                cq_head: cq.add(p.cq_off.head as usize) as *const AtomicU32,
                cq_tail: cq.add(p.cq_off.tail as usize) as *const AtomicU32,
                cq_mask: *(cq.add(p.cq_off.ring_mask as usize) as *const u32),
                cqes: cq.add(p.cq_off.cqes as usize) as *const Cqe,
                to_submit: 0,
                local_tail: (*sq_tail).load(Ordering::Acquire),
                entries: p.sq_entries,
                _sq_map: sq_map,
                _cq_map: cq_map,
                _sqe_map: sqe_map,
            })
        }
    }

    fn enter(&mut self, min: u32) -> io::Result<()> {
        loop {
            let flags = if min > 0 { IORING_ENTER_GETEVENTS } else { 0 };
            // SAFETY: plain syscall on our ring fd, no signal mask.
            let r = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.fd,
                    self.to_submit,
                    min,
                    flags,
                    std::ptr::null::<u8>(),
                    0usize,
                )
            };
            if r < 0 {
                let e = io::Error::last_os_error();
                match e.raw_os_error() {
                    Some(libc::EINTR) => continue,
                    Some(libc::EAGAIN) | Some(libc::EBUSY) if min == 0 => return Ok(()),
                    _ => return Err(e),
                }
            }
            self.to_submit -= (r as u32).min(self.to_submit);
            return Ok(());
        }
    }

    fn drain(&mut self, out: &mut Vec<(u64, i32)>) {
        // SAFETY: ring pointers valid for our lifetime; we are the only CQ consumer.
        unsafe {
            let mut head = (*self.cq_head).load(Ordering::Relaxed);
            let tail = (*self.cq_tail).load(Ordering::Acquire);
            while head != tail {
                let c = *self.cqes.add((head & self.cq_mask) as usize);
                out.push((c.user_data, c.res));
                head = head.wrapping_add(1);
            }
            (*self.cq_head).store(head, Ordering::Release);
        }
    }
}

impl Backend for UringBackend {
    fn push(&mut self, id: u64, fd: RawFd, off: u64, len: u32, buf: *mut u8) -> io::Result<()> {
        if self.to_submit >= self.entries {
            self.enter(0)?;
            if self.to_submit >= self.entries {
                return Err(io::Error::other("io_uring SQ full"));
            }
        }
        let idx = self.local_tail & self.sq_mask;
        let sqe = Sqe {
            opcode: IORING_OP_READ,
            fd,
            off,
            addr: buf as u64,
            len,
            user_data: id,
            ..Default::default()
        };
        // SAFETY: idx < sq entries; we are the only SQ producer.
        unsafe {
            *self.sqes.add(idx as usize) = sqe;
            *self.sq_array.add(idx as usize) = idx;
            self.local_tail = self.local_tail.wrapping_add(1);
            (*self.sq_tail).store(self.local_tail, Ordering::Release);
        }
        self.to_submit += 1;
        Ok(())
    }

    fn submit_and_wait(&mut self, min: usize, out: &mut Vec<(u64, i32)>) -> io::Result<()> {
        let before = out.len();
        self.drain(out);
        let need = (min.saturating_sub(out.len() - before)) as u32;
        if self.to_submit > 0 || need > 0 {
            self.enter(need)?;
            self.drain(out);
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "io_uring"
    }
}

impl Drop for UringBackend {
    fn drop(&mut self) {
        // SAFETY: closing our ring fd (mappings dropped after).
        unsafe { libc::close(self.fd) };
    }
}
