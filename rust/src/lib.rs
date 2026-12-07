use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use std::cmp::Ordering;
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Edge {
    key: u64,
    rank: u32,
    level: f64,
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn descending(a: f64, b: f64) -> Ordering {
    if a == b { Ordering::Equal } else { b.total_cmp(&a) }
}

fn compute(
    x: &[f64],
    n: usize,
    dim: usize,
    knn: &[i64],
    kmax: usize,
    ell: &[f64],
    scales: &[i64],
    mreach: bool,
) -> PyResult<(Vec<f64>, Vec<i64>)> {
    if n == 0 || scales.is_empty() {
        return Ok((vec![0.0; scales.len()], vec![0; scales.len()]));
    }
    if n > 3_037_000_499usize {
        return Err(PyOverflowError::new_err("n is too large for int64 edge-key encoding"));
    }
    if kmax > u32::MAX as usize {
        return Err(PyOverflowError::new_err("kNN rank exceeds uint32 capacity"));
    }
    let sort_base = (kmax as u128) + 1;
    let max_code = (i64::MAX as u128) / sort_base;
    if (n as u128) * (n as u128) > max_code {
        return Err(PyOverflowError::new_err("ranked edge-key encoding exceeds int64 capacity"));
    }
    let edge_capacity = n.checked_mul(kmax)
        .ok_or_else(|| PyOverflowError::new_err("kNN edge count exceeds addressable memory"))?;
    if knn.len() != edge_capacity || ell.len() != n || x.len() != n.saturating_mul(dim) {
        return Err(PyValueError::new_err("input arrays have inconsistent dimensions"));
    }
    if x.iter().chain(ell.iter()).any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("Rust backend requires finite coordinates and density values"));
    }
    for &k in scales {
        if k < 1 || k as usize > kmax {
            return Err(PyValueError::new_err(
                "every scale must be between 1 and knn_idx.shape[1]",
            ));
        }
    }

    let mut edges = Vec::with_capacity(edge_capacity);
    for i in 0..n {
        for j in 0..kmax {
            let dst_i = knn[i * kmax + j];
            if dst_i < 0 || dst_i as usize >= n {
                return Err(PyValueError::new_err("kNN index outside [0, n)"));
            }
            let dst = dst_i as usize;
            let (a, b) = if i <= dst { (i, dst) } else { (dst, i) };
            let key = (a as u64) * (n as u64) + b as u64;
            edges.push(Edge { key, rank: j as u32, level: 0.0 });
        }
    }
    edges.sort_unstable_by(|a, b| a.key.cmp(&b.key).then(a.rank.cmp(&b.rank)));
    let mut write = 0usize;
    for read in 0..edges.len() {
        let edge = edges[read];
        if write == 0 || edges[write - 1].key != edge.key {
            edges[write] = edge;
            write += 1;
        }
    }
    edges.truncate(write);

    for edge in edges.iter_mut() {
        let a = (edge.key / n as u64) as usize;
        let b = (edge.key % n as u64) as usize;
        let da = ell[a];
        let db = ell[b];
        let lo = da.min(db);
        if mreach {
            let mut squared = 0.0;
            for j in 0..dim {
                let delta = x[a * dim + j] - x[b * dim + j];
                squared += delta * delta;
            }
            let distance = squared.sqrt().max(1.0e-300);
            let residual = -distance.ln() - 0.5 * (da + db);
            let hi = da.max(db);
            edge.level = lo + (0.5 * (hi - lo) + residual).min(0.0);
        } else {
            edge.level = lo;
        }
    }

    let mut vertex_order: Vec<usize> = (0..n).collect();
    vertex_order.sort_by(|a, b| descending(ell[*a], ell[*b]).then(a.cmp(b)));

    let mut edge_order: Vec<usize> = (0..edges.len()).collect();
    edge_order.sort_by(|a, b| {
        descending(edges[*a].level, edges[*b].level).then(a.cmp(b))
    });

    let mut maxima = vec![0.0; scales.len()];
    let mut components = vec![0i64; scales.len()];
    let mut parent = vec![0usize; n];
    let mut birth = vec![0.0f64; n];
    let mut root_mode = vec![0usize; n];

    for (s, &k_i) in scales.iter().enumerate() {
        let k = k_i as u32;
        for i in 0..n {
            parent[i] = i;
        }
        let mut iv = 0usize;
        let mut ie = 0usize;
        let mut next_mode = 0usize;
        let mut n_components = 0i64;
        let mut maximum = 0.0f64;

        while iv < n || ie < edge_order.len() {
            while ie < edge_order.len() && edges[edge_order[ie]].rank >= k {
                ie += 1;
            }
            if iv >= n && ie >= edge_order.len() {
                break;
            }
            let take_vertex = if ie >= edge_order.len() {
                true
            } else if iv >= n {
                false
            } else {
                ell[vertex_order[iv]] >= edges[edge_order[ie]].level
            };

            if take_vertex {
                let v = vertex_order[iv];
                iv += 1;
                birth[v] = ell[v];
                root_mode[v] = next_mode;
                next_mode += 1;
                n_components += 1;
            } else {
                let edge = edges[edge_order[ie]];
                ie += 1;
                let a = (edge.key / n as u64) as usize;
                let b = (edge.key % n as u64) as usize;
                let ra = find(&mut parent, a);
                let rb = find(&mut parent, b);
                if ra == rb {
                    continue;
                }
                let (elder, young) = if birth[ra] > birth[rb]
                    || (birth[ra] == birth[rb] && root_mode[ra] < root_mode[rb])
                {
                    (ra, rb)
                } else {
                    (rb, ra)
                };
                let persistence = birth[young] - edge.level;
                if persistence > maximum {
                    maximum = persistence;
                }
                parent[young] = elder;
                n_components -= 1;
            }
        }
        maxima[s] = maximum;
        components[s] = n_components;
    }

    Ok((maxima, components))
}

#[pyfunction]
fn multiscale_msf_statistics<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    knn_idx: PyReadonlyArray2<'py, i64>,
    ell: PyReadonlyArray1<'py, f64>,
    scales: PyReadonlyArray1<'py, i64>,
    mreach: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let x_shape = x.shape();
    let knn_shape = knn_idx.shape();
    if x_shape[0] != knn_shape[0] || x_shape[0] != ell.len() {
        return Err(PyValueError::new_err("X, knn_idx, and ell must have matching row counts"));
    }
    let n = x_shape[0];
    let dim = x_shape[1];
    let kmax = knn_shape[1];
    let x_slice = x.as_slice()?;
    let knn_slice = knn_idx.as_slice()?;
    let ell_slice = ell.as_slice()?;
    let scale_slice = scales.as_slice()?;

    let (maxima, components) = py.allow_threads(|| {
        compute(x_slice, n, dim, knn_slice, kmax, ell_slice, scale_slice, mreach)
    })?;
    Ok((
        PyArray1::from_vec_bound(py, maxima),
        PyArray1::from_vec_bound(py, components),
    ))
}


fn edge_null_maximum(
    perm: &[f64],
    ea: &[i64],
    eb: &[i64],
    resid: &[f64],
    order_v: &mut [usize],
    order_e: &mut [usize],
    elev: &mut [f64],
    parent: &mut [usize],
    birth: &mut [f64],
    root_mode: &mut [usize],
) -> f64 {
    let n = perm.len();
    let ne = ea.len();
    for e in 0..ne {
        let a = ea[e] as usize;
        let b = eb[e] as usize;
        let da = perm[a];
        let db = perm[b];
        let lo = da.min(db);
        let hi = da.max(db);
        let t = 0.5 * (hi - lo) + resid[e];
        elev[e] = if t < 0.0 { lo + t } else { lo };
    }

    for i in 0..n {
        order_v[i] = i;
        parent[i] = i;
    }
    for e in 0..ne {
        order_e[e] = e;
    }
    order_v.sort_unstable_by(|a, b| {
        descending(perm[*a], perm[*b]).then(a.cmp(b))
    });
    order_e.sort_unstable_by(|a, b| {
        descending(elev[*a], elev[*b]).then(a.cmp(b))
    });

    let mut iv = 0usize;
    let mut ie = 0usize;
    let mut next_mode = 0usize;
    let mut maximum = 0.0f64;
    while iv < n || ie < ne {
        let take_vertex = if ie >= ne {
            true
        } else if iv >= n {
            false
        } else {
            perm[order_v[iv]] >= elev[order_e[ie]]
        };
        if take_vertex {
            let v = order_v[iv];
            iv += 1;
            birth[v] = perm[v];
            root_mode[v] = next_mode;
            next_mode += 1;
        } else {
            let e = order_e[ie];
            ie += 1;
            let a = ea[e] as usize;
            let b = eb[e] as usize;
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra == rb {
                continue;
            }
            let (elder, young) = if birth[ra] > birth[rb]
                || (birth[ra] == birth[rb] && root_mode[ra] < root_mode[rb])
            {
                (ra, rb)
            } else {
                (rb, ra)
            };
            let persistence = birth[young] - elev[e];
            if persistence > maximum {
                maximum = persistence;
            }
            parent[young] = elder;
        }
    }
    maximum
}

struct EdgeNullScratch {
    order_v: Vec<usize>,
    order_e: Vec<usize>,
    elev: Vec<f64>,
    parent: Vec<usize>,
    birth: Vec<f64>,
    root_mode: Vec<usize>,
}

impl EdgeNullScratch {
    fn new(n: usize, ne: usize) -> Self {
        Self {
            order_v: vec![0usize; n],
            order_e: vec![0usize; ne],
            elev: vec![0.0f64; ne],
            parent: vec![0usize; n],
            birth: vec![0.0f64; n],
            root_mode: vec![0usize; n],
        }
    }
}

fn compute_edge_null_maxima(
    permutations: &[f64],
    n_perm: usize,
    n: usize,
    ea: &[i64],
    eb: &[i64],
    resid: &[f64],
    n_threads: usize,
) -> PyResult<Vec<f64>> {
    if ea.len() != eb.len() || ea.len() != resid.len() {
        return Err(PyValueError::new_err("edge arrays must have matching lengths"));
    }
    if permutations.len() != n_perm.saturating_mul(n) {
        return Err(PyValueError::new_err("permutation matrix has inconsistent dimensions"));
    }
    if permutations.iter().chain(resid.iter()).any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("permutations and residuals must be finite"));
    }
    for i in 0..ea.len() {
        if ea[i] < 0 || eb[i] < 0 || ea[i] as usize >= n || eb[i] as usize >= n {
            return Err(PyValueError::new_err("edge endpoint outside [0, n)"));
        }
    }
    if n == 0 {
        return Ok(vec![0.0; n_perm]);
    }
    let threads = n_threads.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|err| PyValueError::new_err(format!("failed to create Rust worker pool: {err}")))?;

    let maxima = pool.install(|| {
        permutations
            .par_chunks_exact(n)
            .map_init(
                || EdgeNullScratch::new(n, ea.len()),
                |scratch, perm| {
                    edge_null_maximum(
                        perm, ea, eb, resid,
                        &mut scratch.order_v,
                        &mut scratch.order_e,
                        &mut scratch.elev,
                        &mut scratch.parent,
                        &mut scratch.birth,
                        &mut scratch.root_mode,
                    )
                },
            )
            .collect::<Vec<f64>>()
    });
    Ok(maxima)
}

#[pyfunction]
fn edge_null_maxima_batch<'py>(
    py: Python<'py>,
    permutations: PyReadonlyArray2<'py, f64>,
    ea: PyReadonlyArray1<'py, i64>,
    eb: PyReadonlyArray1<'py, i64>,
    resid: PyReadonlyArray1<'py, f64>,
    n_threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = permutations.shape();
    let n_perm = shape[0];
    let n = shape[1];
    let perm_slice = permutations.as_slice()?;
    let ea_slice = ea.as_slice()?;
    let eb_slice = eb.as_slice()?;
    let resid_slice = resid.as_slice()?;
    let maxima = py.allow_threads(|| {
        compute_edge_null_maxima(
            perm_slice, n_perm, n, ea_slice, eb_slice, resid_slice, n_threads,
        )
    })?;
    Ok(PyArray1::from_vec_bound(py, maxima))
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(multiscale_msf_statistics, m)?)?;
    m.add_function(wrap_pyfunction!(edge_null_maxima_batch, m)?)?;
    Ok(())
}
