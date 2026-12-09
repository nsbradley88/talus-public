//! pread fallback: a pool of `qd` threads, each doing blocking `pread` on the O_DIRECT fds.

use std::collections::VecDeque;
use std::io;
use std::os::fd::RawFd;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use super::Backend;

struct Job {
    id: u64,
    fd: RawFd,
    off: u64,
    len: u32,
    buf: *mut u8,
}

// SAFETY: the buffer belongs to a request pinned until completion (ExpertReader::submit contract).
unsafe impl Send for Job {}

struct Queue {
    jobs: Mutex<(VecDeque<Job>, bool)>,
    cv: Condvar,
}

pub struct PreadBackend {
    q: Arc<Queue>,
    rx: Receiver<(u64, i32)>,
    threads: Vec<JoinHandle<()>>,
}

impl PreadBackend {
    pub fn new(n: usize) -> Self {
        let q = Arc::new(Queue {
            jobs: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
        });
        let (tx, rx) = channel();
        let threads = (0..n.max(1))
            .map(|_| {
                let q = q.clone();
                let tx: Sender<(u64, i32)> = tx.clone();
                std::thread::spawn(move || loop {
                    let job = {
                        let mut g = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(j) = g.0.pop_front() {
                                break j;
                            }
                            if g.1 {
                                return;
                            }
                            g = q.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let res = loop {
                        // SAFETY: buf..buf+len is valid for writes until this job's completion is consumed.
                        let r = unsafe {
                            libc::pread(
                                job.fd,
                                job.buf as *mut libc::c_void,
                                job.len as usize,
                                job.off as libc::off_t,
                            )
                        };
                        if r < 0 {
                            let e = io::Error::last_os_error()
                                .raw_os_error()
                                .unwrap_or(libc::EIO);
                            if e == libc::EINTR {
                                continue;
                            }
                            break -e;
                        }
                        break r as i32;
                    };
                    if tx.send((job.id, res)).is_err() {
                        return;
                    }
                })
            })
            .collect();
        PreadBackend { q, rx, threads }
    }
}

impl Backend for PreadBackend {
    fn push(&mut self, id: u64, fd: RawFd, off: u64, len: u32, buf: *mut u8) -> io::Result<()> {
        let mut g = self.q.jobs.lock().unwrap_or_else(|e| e.into_inner());
        g.0.push_back(Job {
            id,
            fd,
            off,
            len,
            buf,
        });
        self.q.cv.notify_one();
        Ok(())
    }

    fn submit_and_wait(&mut self, min: usize, out: &mut Vec<(u64, i32)>) -> io::Result<()> {
        let mut got = 0;
        while got < min {
            match self.rx.recv() {
                Ok(c) => {
                    out.push(c);
                    got += 1;
                }
                Err(_) => return Err(io::Error::other("pread workers gone")),
            }
        }
        while let Ok(c) = self.rx.try_recv() {
            out.push(c);
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "pread"
    }
}

impl Drop for PreadBackend {
    fn drop(&mut self) {
        {
            let mut g = self.q.jobs.lock().unwrap_or_else(|e| e.into_inner());
            g.1 = true;
        }
        self.q.cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
