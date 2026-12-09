//! Memory planner of a store-backed MoE engine: which leading layers keep their routed experts resident and how many
//! bytes the slot pool of the rest gets, under a hard floor of free memory. Model-agnostic: the engine passes byte
//! counts per layer; the policy is "resident first, pool takes the rest, refuse below the floor".

/// Inputs, all in bytes.
#[derive(Debug, Clone)]
pub struct MemPlanIn {
    /// Memory the process can still take (MemAvailable before the engine allocates).
    pub avail: u64,
    /// Free memory that must remain after every allocation (the 8 GiB rule).
    pub floor: u64,
    /// Everything else the engine will allocate: backbone weights, KV/compressed caches at max context, activations,
    /// staging/bounce buffers, Engram rows.
    pub fixed: u64,
    /// Routed-expert bytes of each layer, in layer order (0 for dense layers).
    pub layer_bytes: Vec<u64>,
    /// Smallest useful pool for the layers `c..` if `c` is the cut (index `c`, len = layers + 1, last = 0): enough
    /// slots for one record of every class plus spares.
    pub min_pool: Vec<u64>,
}

/// The plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemPlan {
    /// Layers `< cut` resident, `>= cut` through the store.
    pub cut: usize,
    /// Pool bytes for the store layers (0 when every layer is resident); never above their total.
    pub pool: u64,
    /// Headroom left above the floor after resident + pool + fixed.
    pub slack: u64,
}

/// Plan: the largest resident prefix that still leaves the store its minimum pool, the pool gets the remaining
/// budget (capped at the stored bytes). Err when even an all-store plan breaks the floor.
pub fn plan_memory(p: &MemPlanIn) -> Result<MemPlan, String> {
    let n = p.layer_bytes.len();
    if p.min_pool.len() != n + 1 {
        return Err(format!(
            "min_pool has {} entries, want {}",
            p.min_pool.len(),
            n + 1
        ));
    }
    let budget = p.avail.checked_sub(p.floor + p.fixed).ok_or_else(|| {
        format!(
            "below the floor: available {:.2} GiB < floor {:.2} GiB + fixed {:.2} GiB",
            gib(p.avail),
            gib(p.floor),
            gib(p.fixed)
        )
    })?;
    let total: u64 = p.layer_bytes.iter().sum();
    let mut resident = 0u64;
    let mut best = None;
    for c in 0..=n {
        let stored = total - resident;
        let need = resident + p.min_pool[c].min(stored);
        if need > budget {
            break;
        }
        best = Some((c, resident));
        if c < n {
            resident += p.layer_bytes[c];
        }
    }
    let (cut, resident) = best.ok_or_else(|| {
        format!(
            "below the floor: the minimum pool {:.2} GiB does not fit in {:.2} GiB",
            gib(p.min_pool[0]),
            gib(budget)
        )
    })?;
    let stored = total - resident;
    let pool = (budget - resident).min(stored);
    Ok(MemPlan {
        cut,
        pool: if cut == n { 0 } else { pool },
        slack: budget - resident - if cut == n { 0 } else { pool },
    })
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inp(avail: u64, fixed: u64, layers: &[u64], min_each: u64) -> MemPlanIn {
        let n = layers.len();
        MemPlanIn {
            avail,
            floor: 8,
            fixed,
            layer_bytes: layers.to_vec(),
            min_pool: (0..=n).map(|c| (n - c) as u64 * min_each).collect(),
        }
    }

    #[test]
    fn all_resident_when_it_fits() {
        let p = plan_memory(&inp(100, 10, &[20, 20, 20], 2)).unwrap();
        assert_eq!(
            p,
            MemPlan {
                cut: 3,
                pool: 0,
                slack: 22
            }
        );
    }

    #[test]
    fn resident_prefix_then_pool_takes_the_rest() {
        // budget 52: 2 layers resident (40) + min pool 2 fits, 3 do not; pool = 12 of the 20 stored
        let p = plan_memory(&inp(70, 10, &[20, 20, 20], 2)).unwrap();
        assert_eq!(
            p,
            MemPlan {
                cut: 2,
                pool: 12,
                slack: 0
            }
        );
        // budget 39: the second layer would leave no minimum pool for layers 1..
        let p = plan_memory(&inp(57, 10, &[20, 20, 20], 2)).unwrap();
        assert_eq!(
            p,
            MemPlan {
                cut: 1,
                pool: 19,
                slack: 0
            }
        );
    }

    #[test]
    fn refuses_below_the_floor() {
        assert!(plan_memory(&inp(17, 10, &[20, 20], 2)).is_err());
        assert!(plan_memory(&inp(21, 10, &[20, 20], 4)).is_err());
        assert_eq!(plan_memory(&inp(22, 10, &[20, 20], 2)).unwrap().cut, 0);
    }
}
