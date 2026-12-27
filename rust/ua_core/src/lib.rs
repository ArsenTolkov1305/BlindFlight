//! Rust core of the UA-Hybrid 3D planner. A line-by-line port of
//! `uahybrid.planners.ua3d._search_py` (the Python code is the reference and the fallback).
//!
//! Everything is passed as plain bytes / floats so there is no numpy dependency:
//! arrays are little-endian f64, row-major `[ny][nx]`.

use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

type Key = (i32, i32, i32, i32, i32); // (i, j, k, fix_state, radius_level)
type Chain = Vec<(i32, i32, i32, f64, bool, f64, f64)>; // i, j, k, radius, fixed, length, time

const STEPS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

struct Budget {
    head_rad: f64,
    scale: f64,
    wind_bias: f64,
    gust_sigma: f64,
    gust_tau: f64,
    walk: f64,
    k: f64,
}

impl Budget {
    fn gust_var(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        let tau = self.gust_tau;
        self.gust_sigma.powi(2) * (2.0 * tau * t - 2.0 * tau * tau * (1.0 - (-t / tau).exp()))
    }
    fn radius(&self, s: f64, t: f64, fix: f64) -> f64 {
        let s = s.max(0.0);
        let t = t.max(0.0);
        let var = fix * fix
            + (self.head_rad * s).powi(2)
            + (self.scale * s).powi(2)
            + (self.wind_bias * t).powi(2)
            + self.gust_var(t)
            + self.walk * self.walk * s;
        self.k * var.sqrt()
    }
}

/// Wind triangle, identical to `wind.ground_speed_along` (None = not flyable).
fn ground_speed(d: (f64, f64, f64), v: f64, w: (f64, f64, f64), min_gs: f64) -> Option<f64> {
    let norm = (d.0 * d.0 + d.1 * d.1 + d.2 * d.2).sqrt();
    let (dx, dy, dz) = (d.0 / norm, d.1 / norm, d.2 / norm);
    let wd = w.0 * dx + w.1 * dy + w.2 * dz;
    let w2 = w.0 * w.0 + w.1 * w.1 + w.2 * w.2;
    let rad = wd * wd - w2 + v * v;
    if rad < 0.0 {
        return None;
    }
    let vg = wd + rad.sqrt();
    if vg < min_gs {
        None
    } else {
        Some(vg)
    }
}

struct Grid<'a> {
    z: &'a [f64],
    nx: usize,
    ny: usize,
    res: f64,
    x0: f64,
    y0: f64,
}

fn row_max(z: &[f64], nx: usize, ny: usize, w: usize) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for j in 0..ny {
        let row = &z[j * nx..(j + 1) * nx];
        let mut dq: VecDeque<usize> = VecDeque::new();
        let mut next = 0usize;
        for i in 0..nx {
            let hi = (nx - 1).min(i + w);
            while next <= hi {
                while let Some(&b) = dq.back() {
                    if row[b] <= row[next] {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(next);
                next += 1;
            }
            let lo = i.saturating_sub(w);
            while let Some(&f) = dq.front() {
                if f < lo {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            out[j * nx + i] = row[*dq.front().unwrap()];
        }
    }
    out
}

/// Highest ground within `radius` metres of every cell (same footprint as scipy version).
fn dilate(g: &Grid, radius: f64) -> Vec<f64> {
    if radius <= 0.0 {
        return g.z.to_vec();
    }
    let r = (radius / g.res).ceil() as i32;
    let mut widths: Vec<Option<usize>> = Vec::new();
    for dy in -r..=r {
        let mut best: i32 = -1;
        for xx in 0..=r {
            if (((xx * xx + dy * dy) as f64) * (g.res * g.res)) <= radius * radius {
                best = xx;
            }
        }
        widths.push(if best >= 0 { Some(best as usize) } else { None });
    }
    let mut rows: HashMap<usize, Vec<f64>> = HashMap::new();
    for w in widths.iter().flatten() {
        rows.entry(*w)
            .or_insert_with(|| row_max(g.z, g.nx, g.ny, *w));
    }
    let mut out = vec![f64::NEG_INFINITY; g.nx * g.ny];
    for (idx, dy) in (-r..=r).enumerate() {
        let Some(w) = widths[idx] else { continue };
        let h = &rows[&w];
        for j in 0..g.ny as i32 {
            let jj = (j + dy).clamp(0, g.ny as i32 - 1) as usize;
            let src = &h[jj * g.nx..(jj + 1) * g.nx];
            let dst = &mut out[(j as usize) * g.nx..(j as usize + 1) * g.nx];
            for (d, s) in dst.iter_mut().zip(src) {
                if *s > *d {
                    *d = *s;
                }
            }
        }
    }
    out
}

fn height_at(z: &[f64], g: &Grid, x: f64, y: f64) -> f64 {
    let fx = (x - g.x0) / g.res;
    let fy = (y - g.y0) / g.res;
    let i0 = (fx as usize).min(g.nx - 2);
    let j0 = (fy as usize).min(g.ny - 2);
    let (tx, ty) = (fx - i0 as f64, fy - j0 as f64);
    let at = |j: usize, i: usize| z[j * g.nx + i];
    at(j0, i0) * (1.0 - tx) * (1.0 - ty)
        + at(j0, i0 + 1) * tx * (1.0 - ty)
        + at(j0 + 1, i0) * (1.0 - tx) * ty
        + at(j0 + 1, i0 + 1) * tx * ty
}

struct Item {
    f: f64,
    g: f64,
    i: i32,
    j: i32,
    k: i32,
    fs: i32,
    s: f64,
    t: f64,
    len: f64,
    time: f64,
}

impl Item {
    fn cmp_asc(&self, o: &Item) -> Ordering {
        // lexicographic, like a Python tuple
        let fl = [(self.f, o.f), (self.g, o.g)];
        for (a, b) in fl {
            let c = a.partial_cmp(&b).unwrap_or(Ordering::Equal);
            if c != Ordering::Equal {
                return c;
            }
        }
        for (a, b) in [(self.i, o.i), (self.j, o.j), (self.k, o.k), (self.fs, o.fs)] {
            let c = a.cmp(&b);
            if c != Ordering::Equal {
                return c;
            }
        }
        for (a, b) in [
            (self.s, o.s),
            (self.t, o.t),
            (self.len, o.len),
            (self.time, o.time),
        ] {
            let c = a.partial_cmp(&b).unwrap_or(Ordering::Equal);
            if c != Ordering::Equal {
                return c;
            }
        }
        Ordering::Equal
    }
}
impl PartialEq for Item {
    fn eq(&self, o: &Self) -> bool {
        self.cmp_asc(o) == Ordering::Equal
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cmp_asc(self) // BinaryHeap is a max-heap: reverse for a min-heap
    }
}

type Info = (i32, i32, i32, f64, bool, f64, f64);

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn search3d(
    nx: usize,
    ny: usize,
    z_b: &[u8],
    margin_b: &[u8],
    lmsig_b: &[u8],
    wind_tab: Vec<f64>,
    layers: Vec<f64>,
    start: (i32, i32),
    goal: (i32, i32),
    k0: i32,
    lam: f64,
    length_cap: f64,
    p: Vec<f64>,
) -> PyResult<Option<(Chain, usize)>> {
    if p.len() != 18 || nx < 2 || ny < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err("bad parameters"));
    }
    let z = f64s(z_b);
    let margin = f64s(margin_b);
    let lmsig = f64s(lmsig_b);
    if z.len() != nx * ny || margin.len() != nx * ny || lmsig.len() != nx * ny {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "array size mismatch",
        ));
    }
    let nl = layers.len();
    if wind_tab.len() != nl * nl * 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "wind table size mismatch",
        ));
    }
    let (res, x0, y0, airspeed, min_clear) = (p[0], p[1], p[2], p[3], p[4]);
    let tan_up = p[5].to_radians().tan();
    let tan_dn = p[6].to_radians().tan();
    let (bucket, r_max, min_gs, start_sigma) = (p[7], p[8], p[9], p[10]);
    let b = Budget {
        head_rad: p[11].to_radians(),
        scale: p[12],
        wind_bias: p[13],
        gust_sigma: p[14],
        gust_tau: p[15],
        walk: p[16],
        k: p[17],
    };
    let cap = if length_cap.is_nan() {
        None
    } else {
        Some(length_cap)
    };
    let grid = Grid {
        z: &z,
        nx,
        ny,
        res,
        x0,
        y0,
    };
    let mut dil: HashMap<i32, Vec<f64>> = HashMap::new();
    let level_of = |r: f64| (r / bucket) as i32;
    let fix_sigma = |fs: i32| {
        if fs == 0 {
            start_sigma
        } else {
            (fs - 1) as f64
        }
    };
    let zat = |i: i32, j: i32| z[(j as usize) * nx + i as usize];

    let r0 = b.radius(0.0, 0.0, start_sigma);
    if r0 > r_max {
        return Ok(None);
    }
    {
        let d0 = dil
            .entry(level_of(r0))
            .or_insert_with(|| dilate(&grid, (level_of(r0) + 1) as f64 * bucket));
        let z0 = zat(start.0, start.1) + layers[k0 as usize];
        if z0 - d0[(start.1 as usize) * nx + start.0 as usize] < min_clear {
            return Ok(None);
        }
    }
    let h = |i: i32, j: i32| (((i - goal.0) as f64).hypot((j - goal.1) as f64)) * res;

    let key0: Key = (start.0, start.1, k0, 0, level_of(r0));
    let mut g_best: HashMap<Key, f64> = HashMap::new();
    let mut parent: HashMap<Key, Option<Key>> = HashMap::new();
    let mut info: HashMap<Key, Info> = HashMap::new();
    let mut closed: HashSet<Key> = HashSet::new();
    g_best.insert(key0, 0.0);
    parent.insert(key0, None);
    info.insert(key0, (start.0, start.1, k0, r0, false, 0.0, 0.0));
    let mut heap = BinaryHeap::new();
    heap.push(Item {
        f: h(start.0, start.1),
        g: 0.0,
        i: start.0,
        j: start.1,
        k: k0,
        fs: 0,
        s: 0.0,
        t: 0.0,
        len: 0.0,
        time: 0.0,
    });

    while let Some(it) = heap.pop() {
        let Item {
            g,
            i,
            j,
            k,
            fs,
            s,
            t,
            len,
            time,
            ..
        } = it;
        let r_here = b.radius(s, t, fix_sigma(fs));
        let key: Key = (i, j, k, fs, level_of(r_here));
        if closed.contains(&key) || g > g_best.get(&key).copied().unwrap_or(f64::INFINITY) + 1e-9 {
            continue;
        }
        if (i, j) == goal {
            let mut chain: Chain = Vec::new();
            let mut cur = Some(key);
            while let Some(c) = cur {
                chain.push(info[&c]);
                cur = parent[&c];
            }
            chain.reverse();
            return Ok(Some((chain, closed.len())));
        }
        closed.insert(key);
        let zi = zat(i, j) + layers[k as usize];
        for (dx, dy) in STEPS {
            let (ni, nj) = (i + dx, j + dy);
            if ni < 0 || nj < 0 || ni >= nx as i32 || nj >= ny as i32 {
                continue;
            }
            let ds = ((dx * dx + dy * dy) as f64).sqrt() * res;
            for dk in -1..=1 {
                let nk = k + dk;
                if nk < 0 || nk >= nl as i32 {
                    continue;
                }
                let zn = zat(ni, nj) + layers[nk as usize];
                let dz = zn - zi;
                if dz > tan_up * ds || -dz > tan_dn * ds {
                    continue;
                }
                let l = (ds * ds + dz * dz).sqrt();
                let dirn = (dx as f64 * res / l, dy as f64 * res / l, dz / l);
                let wi = ((k as usize) * nl + nk as usize) * 3;
                let w = (wind_tab[wi], wind_tab[wi + 1], wind_tab[wi + 2]);
                let Some(vg) = ground_speed(dirn, airspeed, w, min_gs) else {
                    continue;
                };
                let (s_pre, t_pre) = (s + l, t + l / vg);
                let r_pre = b.radius(s_pre, t_pre, fix_sigma(fs));
                if r_pre > r_max {
                    continue;
                }
                let new_len = len + l;
                if let Some(c) = cap {
                    if new_len + h(ni, nj) > c + 1e-6 {
                        continue;
                    }
                }
                let lv = level_of(r_pre);
                let d = dil
                    .entry(lv)
                    .or_insert_with(|| dilate(&grid, (lv + 1) as f64 * bucket));
                if zn - d[(nj as usize) * nx + ni as usize] < min_clear
                    || zi - d[(j as usize) * nx + i as usize] < min_clear
                {
                    continue;
                }
                let xm = x0 + 0.5 * (i + ni) as f64 * res;
                let ym = y0 + 0.5 * (j + nj) as f64 * res;
                if height_at(d, &grid, xm, ym) > 0.5 * (zi + zn) - min_clear {
                    continue;
                }
                let m = margin[(nj as usize) * nx + ni as usize];
                let fixed = m >= r_pre && m > 0.0;
                let (n_s, n_t, n_fs, r_new) = if fixed {
                    let fs2 = 1 + lmsig[(nj as usize) * nx + ni as usize].ceil() as i32;
                    (0.0, 0.0, fs2, b.radius(0.0, 0.0, fix_sigma(fs2)))
                } else {
                    (s_pre, t_pre, fs, r_pre)
                };
                let nkey: Key = (ni, nj, nk, n_fs, level_of(r_new));
                if closed.contains(&nkey) {
                    continue;
                }
                let ng = g + l * (1.0 + lam * r_pre / r_max);
                if ng < g_best.get(&nkey).copied().unwrap_or(f64::INFINITY) {
                    g_best.insert(nkey, ng);
                    parent.insert(nkey, Some(key));
                    info.insert(nkey, (ni, nj, nk, r_new, fixed, new_len, time + l / vg));
                    heap.push(Item {
                        f: ng + h(ni, nj),
                        g: ng,
                        i: ni,
                        j: nj,
                        k: nk,
                        fs: n_fs,
                        s: n_s,
                        t: n_t,
                        len: new_len,
                        time: time + l / vg,
                    });
                }
            }
        }
    }
    Ok(None)
}

#[pymodule]
fn ua_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(search3d, m)?)?;
    Ok(())
}
