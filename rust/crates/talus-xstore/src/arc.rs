//! Adaptive Replacement Cache (Megiddo & Modha 2003) over dense expert keys, one global instance for all layers.
//!
//! Item-count based (`c` = slots), like the wave-1 simulator (`rd-nvx/tools/sim2.py` class `ARC`); with one
//! class and no pins every decision is identical to it (checked against the Python numbers by `xstore-sim`).
//! Two extensions for the real pool:
//!
//! * **Slot classes.** An admitted item needs a free slot *of its class*. `replace` evicts only when that class
//!   is full, and picks the victim list (T1 vs T2) by the global ARC rule but the victim from the class's
//!   sub-list. With one class this is exactly ARC: `replace` runs iff `|T1|+|T2| = c`.
//! * **Pins.** Pinned items (the in-flight layer's experts, reads in flight) are skipped as victims.
//!
//! All operations are O(1) except victim search, which walks past pinned items from the LRU end.

use crate::NIL;

pub const NONE: u8 = 0;
pub const T1: u8 = 1;
pub const T2: u8 = 2;
pub const B1: u8 = 3;
pub const B2: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArcError {
    AllPinned { class: u16 },
}

#[derive(Clone, Copy, Debug, Default)]
struct Links {
    head: u32,
    tail: u32,
    len: usize,
}

impl Links {
    const EMPTY: Links = Links {
        head: NIL,
        tail: NIL,
        len: 0,
    };
}

fn link_tail(prev: &mut [u32], next: &mut [u32], ls: &mut Links, k: u32) {
    prev[k as usize] = ls.tail;
    next[k as usize] = NIL;
    if ls.tail == NIL {
        ls.head = k;
    } else {
        next[ls.tail as usize] = k;
    }
    ls.tail = k;
    ls.len += 1;
}

fn unlink(prev: &mut [u32], next: &mut [u32], ls: &mut Links, k: u32) {
    let (p, n) = (prev[k as usize], next[k as usize]);
    if p == NIL {
        ls.head = n;
    } else {
        next[p as usize] = n;
    }
    if n == NIL {
        ls.tail = p;
    } else {
        prev[n as usize] = p;
    }
    prev[k as usize] = NIL;
    next[k as usize] = NIL;
    ls.len -= 1;
}

/// The ARC lists in LRU→MRU order plus the adaptation target: what warm start persists.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArcSnapshot {
    pub p: usize,
    pub t1: Vec<u32>,
    pub t2: Vec<u32>,
    pub b1: Vec<u32>,
    pub b2: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct ArcPolicy {
    c: usize,
    p: usize,
    list: Vec<u8>,
    prev: Vec<u32>,
    next: Vec<u32>,
    cprev: Vec<u32>,
    cnext: Vec<u32>,
    lists: [Links; 5],
    clists: Vec<[Links; 2]>,
    class_of: Vec<u16>,
}

impl ArcPolicy {
    /// `class_of[key]` gives each key's slot class; `c` = total slots over all classes.
    pub fn new(c: usize, class_of: Vec<u16>) -> Self {
        let n = class_of.len();
        let nc = class_of.iter().map(|&c| c as usize + 1).max().unwrap_or(1);
        ArcPolicy {
            c,
            p: 0,
            list: vec![NONE; n],
            prev: vec![NIL; n],
            next: vec![NIL; n],
            cprev: vec![NIL; n],
            cnext: vec![NIL; n],
            lists: [Links::EMPTY; 5],
            clists: vec![[Links::EMPTY; 2]; nc],
            class_of,
        }
    }

    pub fn capacity(&self) -> usize {
        self.c
    }
    pub fn target_p(&self) -> usize {
        self.p
    }
    pub fn len(&self, l: u8) -> usize {
        self.lists[l as usize].len
    }
    pub fn is_empty(&self) -> bool {
        self.lists[T1 as usize].len + self.lists[T2 as usize].len == 0
    }
    pub fn list_of(&self, k: u32) -> u8 {
        self.list[k as usize]
    }
    /// Resident (in T1 or T2).
    pub fn contains(&self, k: u32) -> bool {
        matches!(self.list[k as usize], T1 | T2)
    }
    pub fn class_of(&self, k: u32) -> u16 {
        self.class_of[k as usize]
    }

    fn push_mru(&mut self, l: u8, k: u32) {
        debug_assert_eq!(self.list[k as usize], NONE);
        self.list[k as usize] = l;
        link_tail(
            &mut self.prev,
            &mut self.next,
            &mut self.lists[l as usize],
            k,
        );
        if l == T1 || l == T2 {
            let c = self.class_of[k as usize] as usize;
            link_tail(
                &mut self.cprev,
                &mut self.cnext,
                &mut self.clists[c][(l - 1) as usize],
                k,
            );
        }
    }

    fn remove(&mut self, k: u32) {
        let l = self.list[k as usize];
        debug_assert_ne!(l, NONE);
        unlink(
            &mut self.prev,
            &mut self.next,
            &mut self.lists[l as usize],
            k,
        );
        if l == T1 || l == T2 {
            let c = self.class_of[k as usize] as usize;
            unlink(
                &mut self.cprev,
                &mut self.cnext,
                &mut self.clists[c][(l - 1) as usize],
                k,
            );
        }
        self.list[k as usize] = NONE;
    }

    fn drop_lru(&mut self, l: u8) {
        let h = self.lists[l as usize].head;
        if h != NIL {
            self.remove(h);
        }
    }

    fn first_unpinned_class(&self, l: u8, cls: u16, pinned: &impl Fn(u32) -> bool) -> Option<u32> {
        let mut k = self.clists[cls as usize][(l - 1) as usize].head;
        while k != NIL {
            if !pinned(k) {
                return Some(k);
            }
            k = self.cnext[k as usize];
        }
        None
    }

    fn first_unpinned(&self, l: u8, pinned: &impl Fn(u32) -> bool) -> Option<u32> {
        let mut k = self.lists[l as usize].head;
        while k != NIL {
            if !pinned(k) {
                return Some(k);
            }
            k = self.next[k as usize];
        }
        None
    }

    /// Move a resident victim to its ghost list (T1→B1, T2→B2); frees one slot of its class.
    fn evict_to_ghost(&mut self, v: u32, free: &mut [u32], evicted: &mut Vec<u32>) {
        let l = self.list[v as usize];
        self.remove(v);
        self.push_mru(if l == T1 { B1 } else { B2 }, v);
        free[self.class_of[v as usize] as usize] += 1;
        evicted.push(v);
    }

    /// ARC REPLACE for an incoming item of class `cls`: a no-op while the class has a free slot.
    fn replace(
        &mut self,
        cls: u16,
        in_b2: bool,
        free: &mut [u32],
        pinned: &impl Fn(u32) -> bool,
        evicted: &mut Vec<u32>,
    ) -> Result<(), ArcError> {
        if free[cls as usize] > 0 {
            return Ok(());
        }
        let l1 = self.lists[T1 as usize].len;
        let t1c = self.first_unpinned_class(T1, cls, pinned);
        let v = match t1c {
            Some(v) if l1 > self.p || (in_b2 && l1 == self.p) => v,
            _ => match self.first_unpinned_class(T2, cls, pinned) {
                Some(v) => v,
                None => t1c.ok_or(ArcError::AllPinned { class: cls })?,
            },
        };
        self.evict_to_ghost(v, free, evicted);
        Ok(())
    }

    /// Hit on a resident item: move to T2's MRU end.
    pub fn hit(&mut self, k: u32) {
        debug_assert!(self.contains(k));
        self.remove(k);
        self.push_mru(T2, k);
    }

    /// Admit a missing item (cache miss, possibly a ghost hit). `free[class]` counts free slots and is updated:
    /// +1 per evicted item (pushed to `evicted`, whose slots the caller frees), -1 for the admitted item.
    pub fn admit(
        &mut self,
        k: u32,
        free: &mut [u32],
        pinned: &impl Fn(u32) -> bool,
        evicted: &mut Vec<u32>,
    ) -> Result<(), ArcError> {
        debug_assert!(!self.contains(k));
        let c = self.c;
        let cls = self.class_of[k as usize];
        match self.list[k as usize] {
            B1 => {
                let d = (self.lists[B2 as usize].len / self.lists[B1 as usize].len.max(1)).max(1);
                self.p = (self.p + d).min(c);
                self.replace(cls, false, free, pinned, evicted)?;
                self.remove(k);
                self.push_mru(T2, k);
            }
            B2 => {
                let d = (self.lists[B1 as usize].len / self.lists[B2 as usize].len.max(1)).max(1);
                self.p = self.p.saturating_sub(d);
                self.replace(cls, true, free, pinned, evicted)?;
                self.remove(k);
                self.push_mru(T2, k);
            }
            _ => {
                let (t1, b1) = (self.lists[T1 as usize].len, self.lists[B1 as usize].len);
                let (t2, b2) = (self.lists[T2 as usize].len, self.lists[B2 as usize].len);
                let l1 = t1 + b1;
                if l1 == c {
                    if t1 < c {
                        self.drop_lru(B1);
                        self.replace(cls, false, free, pinned, evicted)?;
                    } else {
                        // T1 holds the whole cache: drop its LRU outright (no ghost), preferring our class
                        let v = if free[cls as usize] == 0 {
                            self.first_unpinned_class(T1, cls, pinned)
                        } else {
                            self.first_unpinned(T1, pinned)
                        }
                        .ok_or(ArcError::AllPinned { class: cls })?;
                        self.remove(v);
                        free[self.class_of[v as usize] as usize] += 1;
                        evicted.push(v);
                    }
                } else if l1 < c && l1 + t2 + b2 >= c {
                    if l1 + t2 + b2 >= 2 * c && b2 > 0 {
                        self.drop_lru(B2);
                    }
                    self.replace(cls, false, free, pinned, evicted)?;
                }
                self.push_mru(T1, k);
            }
        }
        // class guard: with several classes (or pins) the global rule can leave our class full
        if free[cls as usize] == 0 {
            let pk = |x: u32| x == k || pinned(x);
            if let Err(e) = self.replace(cls, false, free, &pk, evicted) {
                self.remove(k);
                return Err(e);
            }
        }
        free[cls as usize] -= 1;
        Ok(())
    }

    /// Remove a resident item without a ghost (failed read): frees its slot.
    pub fn forget(&mut self, k: u32, free: &mut [u32]) {
        if self.contains(k) {
            self.remove(k);
            free[self.class_of[k as usize] as usize] += 1;
        } else if self.list[k as usize] != NONE {
            self.remove(k);
        }
    }

    fn walk(&self, l: u8) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.lists[l as usize].len);
        let mut k = self.lists[l as usize].head;
        while k != NIL {
            out.push(k);
            k = self.next[k as usize];
        }
        out
    }

    pub fn snapshot(&self) -> ArcSnapshot {
        ArcSnapshot {
            p: self.p,
            t1: self.walk(T1),
            t2: self.walk(T2),
            b1: self.walk(B1),
            b2: self.walk(B2),
        }
    }

    /// Rebuild the lists from a snapshot into an empty policy. Residents beyond a class's free slots are
    /// demoted LRU-first to their ghost list. Returns the resident keys (LRU→MRU, T1 then T2) the caller loads.
    pub fn restore(&mut self, s: &ArcSnapshot, free: &mut [u32]) -> Vec<u32> {
        assert!(self.is_empty() && self.lists[B1 as usize].len + self.lists[B2 as usize].len == 0);
        let n = self.list.len() as u32;
        let ok = |k: &u32| *k < n;
        // count residents per class, demote the LRU-most of T1 first, then T2, until each class fits
        let mut room: Vec<u32> = free.to_vec();
        let mut keep_t1 = vec![false; s.t1.len()];
        let mut keep_t2 = vec![false; s.t2.len()];
        for (i, k) in s.t2.iter().enumerate().rev().filter(|(_, k)| ok(k)) {
            let c = self.class_of[*k as usize] as usize;
            if room[c] > 0 {
                room[c] -= 1;
                keep_t2[i] = true;
            }
        }
        for (i, k) in s.t1.iter().enumerate().rev().filter(|(_, k)| ok(k)) {
            let c = self.class_of[*k as usize] as usize;
            if room[c] > 0 {
                room[c] -= 1;
                keep_t1[i] = true;
            }
        }
        let mut seen = vec![false; n as usize];
        let mut push = |me: &mut Self, l: u8, k: u32| {
            if k < n && !seen[k as usize] {
                seen[k as usize] = true;
                me.push_mru(l, k);
            }
        };
        let mut residents = Vec::new();
        // ghosts first (demoted residents join their ghost list's MRU end, after the saved ghosts)
        for &k in &s.b1 {
            push(self, B1, k);
        }
        for (i, &k) in s.t1.iter().enumerate() {
            if !keep_t1[i] {
                push(self, B1, k);
            }
        }
        for &k in &s.b2 {
            push(self, B2, k);
        }
        for (i, &k) in s.t2.iter().enumerate() {
            if !keep_t2[i] {
                push(self, B2, k);
            }
        }
        for (i, &k) in s.t1.iter().enumerate() {
            if keep_t1[i] && k < n && self.list[k as usize] == NONE {
                push(self, T1, k);
                free[self.class_of[k as usize] as usize] -= 1;
                residents.push(k);
            }
        }
        for (i, &k) in s.t2.iter().enumerate() {
            if keep_t2[i] && k < n && self.list[k as usize] == NONE {
                push(self, T2, k);
                free[self.class_of[k as usize] as usize] -= 1;
                residents.push(k);
            }
        }
        // trim ghosts to the ARC bounds (|T1|+|B1| <= c, total <= 2c)
        while self.lists[T1 as usize].len + self.lists[B1 as usize].len > self.c
            && self.lists[B1 as usize].len > 0
        {
            self.drop_lru(B1);
        }
        while self.lists.iter().map(|l| l.len).sum::<usize>() > 2 * self.c
            && self.lists[B2 as usize].len > 0
        {
            self.drop_lru(B2);
        }
        self.p = s.p.min(self.c);
        residents
    }

    /// Structural invariants (tests and debug checks). Returns a description of the first violation.
    pub fn check(&self) -> Result<(), String> {
        let mut counted = [0usize; 5];
        for (l, links) in self.lists.iter().enumerate().skip(1) {
            let w = self.walk(l as u8);
            if w.len() != links.len {
                return Err(format!("list {l}: walk {} != len {}", w.len(), links.len));
            }
            for &k in &w {
                if self.list[k as usize] != l as u8 {
                    return Err(format!(
                        "key {k} in list {l} tagged {}",
                        self.list[k as usize]
                    ));
                }
            }
            counted[l] = w.len();
        }
        let tagged = self.list.iter().filter(|&&t| t != NONE).count();
        if tagged != counted.iter().sum::<usize>() {
            return Err("tagged keys not all linked".into());
        }
        for (ci, cl) in self.clists.iter().enumerate() {
            for (j, links) in cl.iter().enumerate() {
                let mut n = 0;
                let mut k = links.head;
                while k != NIL {
                    if self.class_of[k as usize] as usize != ci
                        || self.list[k as usize] != j as u8 + 1
                    {
                        return Err(format!("class list {ci}/{j} holds key {k}"));
                    }
                    n += 1;
                    k = self.cnext[k as usize];
                }
                if n != links.len {
                    return Err(format!(
                        "class list {ci}/{j}: walk {n} != len {}",
                        links.len
                    ));
                }
            }
        }
        let (t1, t2, b1, b2) = (counted[1], counted[2], counted[3], counted[4]);
        if t1 + t2 > self.c {
            return Err(format!("|T1|+|T2| = {} > c = {}", t1 + t2, self.c));
        }
        if t1 + b1 > self.c {
            return Err(format!("|T1|+|B1| = {} > c = {}", t1 + b1, self.c));
        }
        if t1 + t2 + b1 + b2 > 2 * self.c {
            return Err(format!("directory {} > 2c", t1 + t2 + b1 + b2));
        }
        if self.p > self.c {
            return Err(format!("p = {} > c", self.p));
        }
        Ok(())
    }

    /// Residents of a class (T1 ∪ T2).
    pub fn resident_in_class(&self, cls: u16) -> usize {
        let cl = &self.clists[cls as usize];
        cl[0].len + cl[1].len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::XorShift;
    use std::collections::{HashMap, VecDeque};

    /// Straight transcription of sim2.py's ARC (item counts, one class) for differential testing.
    struct PyArc {
        c: usize,
        p: usize,
        t1: VecDeque<u32>,
        t2: VecDeque<u32>,
        b1: VecDeque<u32>,
        b2: VecDeque<u32>,
    }
    fn rm(d: &mut VecDeque<u32>, k: u32) -> bool {
        if let Some(i) = d.iter().position(|&x| x == k) {
            d.remove(i);
            true
        } else {
            false
        }
    }
    impl PyArc {
        fn has(&self, k: u32) -> bool {
            self.t1.contains(&k) || self.t2.contains(&k)
        }
        fn hit(&mut self, k: u32) {
            if !rm(&mut self.t1, k) {
                rm(&mut self.t2, k);
            }
            self.t2.push_back(k);
        }
        fn replace(&mut self, in_b2: bool) {
            if !self.t1.is_empty() && (self.t1.len() > self.p || (in_b2 && self.t1.len() == self.p))
            {
                let v = self.t1.pop_front().unwrap();
                self.b1.push_back(v);
            } else if !self.t2.is_empty() {
                let v = self.t2.pop_front().unwrap();
                self.b2.push_back(v);
            } else if !self.t1.is_empty() {
                let v = self.t1.pop_front().unwrap();
                self.b1.push_back(v);
            }
        }
        fn admit(&mut self, k: u32) {
            let c = self.c;
            if self.b1.contains(&k) {
                self.p = c.min(self.p + 1.max(self.b2.len() / self.b1.len().max(1)));
                self.replace(false);
                rm(&mut self.b1, k);
                self.t2.push_back(k);
                return;
            }
            if self.b2.contains(&k) {
                self.p = self
                    .p
                    .saturating_sub(1.max(self.b1.len() / self.b2.len().max(1)));
                self.replace(true);
                rm(&mut self.b2, k);
                self.t2.push_back(k);
                return;
            }
            let l1 = self.t1.len() + self.b1.len();
            let tot = l1 + self.t2.len() + self.b2.len();
            if l1 == c {
                if self.t1.len() < c {
                    self.b1.pop_front();
                    self.replace(false);
                } else {
                    self.t1.pop_front();
                }
            } else if l1 < c && tot >= c {
                if tot >= 2 * c && !self.b2.is_empty() {
                    self.b2.pop_front();
                }
                self.replace(false);
            }
            self.t1.push_back(k);
        }
    }

    #[test]
    fn matches_python_arc_single_class() {
        for (seed, c, n) in [
            (1u64, 16usize, 64u32),
            (2, 50, 120),
            (3, 7, 400),
            (4, 100, 101),
        ] {
            let mut r = XorShift::new(seed);
            let mut a = ArcPolicy::new(c, vec![0; n as usize]);
            let mut py = PyArc {
                c,
                p: 0,
                t1: VecDeque::new(),
                t2: VecDeque::new(),
                b1: VecDeque::new(),
                b2: VecDeque::new(),
            };
            let mut free = vec![c as u32];
            let mut ev = Vec::new();
            let none = |_: u32| false;
            // skewed workload with drift: hot set moves every 2000 steps
            for step in 0..20_000u64 {
                let hot = (step / 2000) as u32 * 7;
                let k = if r.below(4) == 0 {
                    r.below(n as u64) as u32
                } else {
                    (hot + r.below(c as u64 / 2 + 1) as u32) % n
                };
                assert_eq!(a.contains(k), py.has(k), "seed {seed} step {step}");
                if a.contains(k) {
                    a.hit(k);
                    py.hit(k);
                } else {
                    ev.clear();
                    a.admit(k, &mut free, &none, &mut ev).unwrap();
                    py.admit(k);
                }
                let s = a.snapshot();
                assert_eq!(s.p, py.p);
                assert_eq!(
                    s.t1,
                    py.t1.iter().copied().collect::<Vec<_>>(),
                    "t1 seed {seed} step {step}"
                );
                assert_eq!(s.t2, py.t2.iter().copied().collect::<Vec<_>>());
                assert_eq!(s.b1, py.b1.iter().copied().collect::<Vec<_>>());
                assert_eq!(s.b2, py.b2.iter().copied().collect::<Vec<_>>());
                assert_eq!(free[0] as usize, c - s.t1.len() - s.t2.len());
            }
            a.check().unwrap();
        }
    }

    #[test]
    fn property_classes_and_pins() {
        // random multi-class workloads with random pins: invariants hold, pinned keys never evicted,
        // per-class residency never exceeds the class's slots
        for seed in 0..40u64 {
            let mut r = XorShift::new(seed + 100);
            let nc = 1 + r.below(4) as usize;
            let n = 50 + r.below(300) as u32;
            let class_of: Vec<u16> = (0..n).map(|_| r.below(nc as u64) as u16).collect();
            let mut items = vec![0u32; nc];
            for &c in &class_of {
                items[c as usize] += 1;
            }
            let slots: Vec<u32> = items.iter().map(|&i| (i / 3).max(3)).collect();
            let c: usize = slots.iter().map(|&s| s as usize).sum();
            let mut a = ArcPolicy::new(c, class_of.clone());
            let mut free = slots.clone();
            let mut pins: HashMap<u32, u32> = HashMap::new();
            let mut ev = Vec::new();
            for step in 0..5000 {
                let k = (r.below(n as u64 / 2) as u32 * 2 + (step / 500) as u32) % n;
                if r.below(10) == 0 {
                    pins.clear();
                    for _ in 0..r.below(4) {
                        let p = r.below(n as u64) as u32;
                        if a.contains(p) {
                            pins.insert(p, 1);
                        }
                    }
                }
                if a.contains(k) {
                    a.hit(k);
                } else {
                    ev.clear();
                    let pinned = |x: u32| pins.contains_key(&x);
                    match a.admit(k, &mut free, &pinned, &mut ev) {
                        Ok(()) => {
                            for v in &ev {
                                assert!(!pins.contains_key(v), "evicted a pinned key");
                                assert!(!a.contains(*v));
                            }
                            assert!(a.contains(k));
                        }
                        Err(ArcError::AllPinned { .. }) => assert!(!a.contains(k)),
                    }
                }
                for (ci, &s) in slots.iter().enumerate() {
                    assert_eq!(
                        a.resident_in_class(ci as u16) as u32 + free[ci],
                        s,
                        "seed {seed} class {ci}"
                    );
                }
                if step % 97 == 0 {
                    a.check()
                        .unwrap_or_else(|e| panic!("seed {seed} step {step}: {e}"));
                }
            }
            a.check().unwrap();
        }
    }

    #[test]
    fn snapshot_restore_roundtrip() {
        let mut r = XorShift::new(9);
        let n = 200u32;
        let class_of: Vec<u16> = (0..n).map(|k| (k % 2) as u16).collect();
        let slots = vec![30u32, 30];
        let mut a = ArcPolicy::new(60, class_of.clone());
        let mut free = slots.clone();
        let mut ev = Vec::new();
        for _ in 0..3000 {
            let k = r.below(90) as u32;
            if a.contains(k) {
                a.hit(k);
            } else {
                a.admit(k, &mut free, &|_| false, &mut ev).unwrap();
            }
        }
        let s = a.snapshot();
        let mut b = ArcPolicy::new(60, class_of.clone());
        let mut free_b = slots.clone();
        let res = b.restore(&s, &mut free_b);
        assert_eq!(b.snapshot(), s);
        assert_eq!(free_b, free);
        assert_eq!(res.len(), s.t1.len() + s.t2.len());
        // smaller pool: residents demoted to ghosts, invariants hold
        let mut c2 = ArcPolicy::new(20, class_of);
        let mut free_c = vec![10u32, 10];
        let res = c2.restore(&s, &mut free_c);
        assert_eq!(res.len(), 20);
        assert_eq!(free_c, vec![0, 0]);
        c2.check().unwrap();
    }
}
