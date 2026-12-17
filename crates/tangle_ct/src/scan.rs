//! A parallel-beam CT scanner's projector and back-projector
//! (`_scanner.acquire`).
//!
//! The sample turns about the z axis. At angle `θ` the detector axis is
//! `e = (cos θ, sin θ)` in the (x, y) plane and rays run along
//! `d = (−sin θ, cos θ)`, through the slice center; detector pixel `k` of a
//! row `width` wide sits at `u = k + 0.5 − width / 2` along `e`. Projection
//! is Joseph's method: step one voxel along whichever of x and y the ray
//! runs closer to, interpolate linearly across the other, and scale by the
//! step's length. Back-projection is pixel-driven with linear interpolation
//! along the detector row. Volumes are `(z, y, x)` and projections
//! `(angle, z, u)`, both C-ordered `f32`.

use crate::filter::parallel_rows;
use crate::{voxel_count, Shape};

/// Line integrals of `sample` (per voxel) at `angles` (radians) into rows
/// `width` pixels wide: an `(angles, nz, width)` array.
pub fn project(sample: &[f32], shape: Shape, angles: &[f64], width: usize) -> Vec<f32> {
    assert_eq!(sample.len(), voxel_count(shape));
    let [nz, ny, nx] = shape;
    let (cx, cy) = (nx as f64 / 2.0, ny as f64 / 2.0);
    let half = width as f64 / 2.0;
    let mut out = vec![0f32; angles.len() * nz * width];
    if out.is_empty() {
        return out;
    }
    parallel_rows(&mut out, width, |row, values| {
        let (a, z) = (row / nz, row % nz);
        let (sin, cos) = angles[a].sin_cos();
        let slice = &sample[z * ny * nx..(z + 1) * ny * nx];
        let (dx, dy) = (-sin, cos);
        for (k, value) in values.iter_mut().enumerate() {
            let u = k as f64 + 0.5 - half;
            // A point on the ray: the detector position through the center.
            let (px, py) = (cx + u * cos, cy + u * sin);
            let mut total = 0.0f64;
            if dy.abs() >= dx.abs() {
                // Step along y: one sample per row, interpolated along x.
                for j in 0..ny {
                    let t = (j as f64 + 0.5 - py) / dy;
                    let x = px + t * dx - 0.5;
                    total += along(&slice[j * nx..(j + 1) * nx], x);
                }
                total /= dy.abs();
            } else {
                for i in 0..nx {
                    let t = (i as f64 + 0.5 - px) / dx;
                    let y = py + t * dy - 0.5;
                    let f = y.floor();
                    let w = (y - f) as f32;
                    let j = f as i64;
                    let mut v = 0f32;
                    if j >= 0 && (j as usize) < ny {
                        v += (1.0 - w) * slice[j as usize * nx + i];
                    }
                    if j + 1 >= 0 && ((j + 1) as usize) < ny {
                        v += w * slice[(j + 1) as usize * nx + i];
                    }
                    total += v as f64;
                }
                total /= dx.abs();
            }
            *value = total as f32;
        }
    });
    out
}

/// Linear interpolation of `row` at index-space `x`, zero outside.
#[inline]
fn along(row: &[f32], x: f64) -> f64 {
    let f = x.floor();
    let w = x - f;
    let i = f as i64;
    let n = row.len() as i64;
    let mut v = 0.0;
    if i >= 0 && i < n {
        v += (1.0 - w) * row[i as usize] as f64;
    }
    if i + 1 >= 0 && i + 1 < n {
        v += w * row[(i + 1) as usize] as f64;
    }
    v
}

/// The sum over `angles` of each `(angles, nz, width)` row of `projections`
/// smeared back along its rays, over a `shape` volume: the back-projection
/// (unscaled; filtered back-projection multiplies by `π / angles`).
pub fn back_project(projections: &[f32], angles: &[f64], width: usize, shape: Shape) -> Vec<f32> {
    let [nz, ny, nx] = shape;
    assert_eq!(projections.len(), angles.len() * nz * width);
    let (cx, cy) = (nx as f64 / 2.0, ny as f64 / 2.0);
    let half = width as f64 / 2.0;
    let trig: Vec<(f64, f64)> = angles.iter().map(|a| a.sin_cos()).collect();
    let mut out = vec![0f32; voxel_count(shape)];
    if out.is_empty() {
        return out;
    }
    parallel_rows(&mut out, nx, |row, values| {
        let (z, j) = (row / ny, row % ny);
        let y = j as f64 + 0.5 - cy;
        for (i, value) in values.iter_mut().enumerate() {
            let x = i as f64 + 0.5 - cx;
            let mut total = 0.0f64;
            for (a, &(sin, cos)) in trig.iter().enumerate() {
                let u = x * cos + y * sin + half - 0.5;
                let start = (a * nz + z) * width;
                total += along(&projections[start..start + width], u);
            }
            *value = total as f32;
        }
    });
    out
}

/// Trilinear sample of `sample` `(nz, ny, nx)` at index-space `(x, y, z)`, zero outside.
#[inline]
fn trilinear(sample: &[f32], nz: usize, ny: usize, nx: usize, x: f64, y: f64, z: f64) -> f64 {
    let fx = x.floor();
    let fy = y.floor();
    let fz = z.floor();
    let wx = x - fx;
    let wy = y - fy;
    let wz = z - fz;
    let ix = fx as i64;
    let iy = fy as i64;
    let iz = fz as i64;
    let mut acc = 0.0;
    for dz in 0..=1i64 {
        let zz = iz + dz;
        if zz < 0 || zz >= nz as i64 {
            continue;
        }
        let wzz = if dz == 0 { 1.0 - wz } else { wz };
        let z_off = zz as usize * ny * nx;
        for dy in 0..=1i64 {
            let yy = iy + dy;
            if yy < 0 || yy >= ny as i64 {
                continue;
            }
            let wyz = wzz * if dy == 0 { 1.0 - wy } else { wy };
            let row = &sample[z_off + yy as usize * nx..z_off + (yy as usize + 1) * nx];
            if ix >= 0 && ix < nx as i64 {
                acc += wyz * (1.0 - wx) * row[ix as usize] as f64;
            }
            if ix + 1 >= 0 && ix + 1 < nx as i64 {
                acc += wyz * wx * row[(ix + 1) as usize] as f64;
            }
        }
    }
    acc
}

/// Bilinear sample of a `(height, width)` projection image at `(v, u)`, zero outside.
#[inline]
fn bilinear_proj(proj: &[f32], height: usize, width: usize, v: f64, u: f64) -> f64 {
    let fv = v.floor();
    let fu = u.floor();
    let wv = v - fv;
    let wu = u - fu;
    let iv = fv as i64;
    let iu = fu as i64;
    let mut acc = 0.0;
    for dv in 0..=1i64 {
        let vv = iv + dv;
        if vv < 0 || vv >= height as i64 {
            continue;
        }
        let wvv = if dv == 0 { 1.0 - wv } else { wv };
        let row = &proj[vv as usize * width..(vv as usize + 1) * width];
        if iu >= 0 && iu < width as i64 {
            acc += wvv * (1.0 - wu) * row[iu as usize] as f64;
        }
        if iu + 1 >= 0 && iu + 1 < width as i64 {
            acc += wvv * wu * row[(iu + 1) as usize] as f64;
        }
    }
    acc
}

/// Circular cone-beam line integrals of `sample` `(nz, ny, nx)` at `angles` (radians)
/// into `(angles, height, width)` with source-to-axis distance `sod` (voxels) and a virtual
/// unit-magnification detector at the rotation axis. Converges to `project` as `sod -> inf`.
pub fn project_cone(
    sample: &[f32],
    shape: Shape,
    angles: &[f64],
    height: usize,
    width: usize,
    sod: f64,
) -> Vec<f32> {
    assert_eq!(sample.len(), voxel_count(shape));
    assert!(sod > 0.0, "sod must be positive");
    let [nz, ny, nx] = shape;
    let (cx, cy, cz) = (nx as f64 / 2.0, ny as f64 / 2.0, nz as f64 / 2.0);
    let half_w = width as f64 / 2.0;
    let half_h = height as f64 / 2.0;
    let mut out = vec![0f32; angles.len() * height * width];
    if out.is_empty() {
        return out;
    }
    let dt = 0.75f64;
    parallel_rows(&mut out, width, |row, values| {
        let (a, v_idx) = (row / height, row % height);
        let (sin, cos) = angles[a].sin_cos();
        let v = v_idx as f64 + 0.5 - half_h;
        for (k, value) in values.iter_mut().enumerate() {
            let u = k as f64 + 0.5 - half_w;
            // Virtual detector pixel at the rotation axis.
            let (px, py, pz) = (u * cos, u * sin, v);
            // Ray from source (sod*sin, -sod*cos, 0) through (px, py, pz).
            let (rx, ry, rz) = (px - sod * sin, py + sod * cos, pz);
            let inv_len = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt();
            let (dx, dy, dz) = (rx * inv_len, ry * inv_len, rz * inv_len);

            // Slab intersection with [-cx, cx] x [-cy, cy] x [-cz, cz].
            let mut t_min = f64::NEG_INFINITY;
            let mut t_max = f64::INFINITY;
            for &(p, d, lim) in &[(px, dx, cx), (py, dy, cy), (pz, dz, cz)] {
                if d.abs() < 1e-12 {
                    if p < -lim || p > lim {
                        t_min = 1.0;
                        t_max = -1.0;
                        break;
                    }
                } else {
                    let t1 = (-lim - p) / d;
                    let t2 = (lim - p) / d;
                    t_min = t_min.max(t1.min(t2));
                    t_max = t_max.min(t1.max(t2));
                }
            }
            if t_max <= t_min {
                *value = 0.0;
                continue;
            }
            let span = t_max - t_min;
            let steps = ((span / dt).ceil() as usize).max(1);
            let step = span / steps as f64;
            let mut total = 0.0f64;
            for s in 0..steps {
                let t = t_min + (s as f64 + 0.5) * step;
                let x = px + t * dx + cx - 0.5;
                let y = py + t * dy + cy - 0.5;
                let z = pz + t * dz + cz - 0.5;
                total += trilinear(sample, nz, ny, nx, x, y, z);
            }
            *value = (total * step) as f32;
        }
    });
    out
}

/// FDK cone-beam back-projection of cosine-weighted, ramp-filtered `(angles, height, width)`
/// projections over `shape` with source-to-axis distance `sod` (voxels).
/// Unscaled: full-scan 360° FDK multiplies by `π / angles`.
pub fn back_project_cone(
    projections: &[f32],
    angles: &[f64],
    height: usize,
    width: usize,
    shape: Shape,
    sod: f64,
) -> Vec<f32> {
    let [nz, ny, nx] = shape;
    assert_eq!(projections.len(), angles.len() * height * width);
    assert!(sod > 0.0, "sod must be positive");
    let (cx, cy, cz) = (nx as f64 / 2.0, ny as f64 / 2.0, nz as f64 / 2.0);
    let half_w = width as f64 / 2.0;
    let half_h = height as f64 / 2.0;
    let trig: Vec<(f64, f64)> = angles.iter().map(|a| a.sin_cos()).collect();
    let mut out = vec![0f32; voxel_count(shape)];
    if out.is_empty() {
        return out;
    }
    let plane = height * width;
    parallel_rows(&mut out, nx, |row, values| {
        let (z, j) = (row / ny, row % ny);
        let zc = z as f64 + 0.5 - cz;
        let y = j as f64 + 0.5 - cy;
        for (i, value) in values.iter_mut().enumerate() {
            let x = i as f64 + 0.5 - cx;
            let mut total = 0.0f64;
            for (a, &(sin, cos)) in trig.iter().enumerate() {
                let s = x * cos + y * sin;
                let t = -x * sin + y * cos;
                let u_mag = (sod + t) / sod;
                if u_mag <= 1e-6 {
                    continue;
                }
                let inv_u = 1.0 / u_mag;
                let u = s * inv_u + half_w - 0.5;
                let v = zc * inv_u + half_h - 0.5;
                let proj = &projections[a * plane..(a + 1) * plane];
                total += bilinear_proj(proj, height, width, v, u) * inv_u * inv_u;
            }
            *value = total as f32;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_centered_disk_projects_to_its_chord_at_every_angle() {
        let n = 32;
        let r = 8.0;
        let mut sample = vec![0f32; n * n];
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (i as f64 + 0.5 - 16.0, j as f64 + 0.5 - 16.0);
                if x * x + y * y <= r * r {
                    sample[j * n + i] = 1.0;
                }
            }
        }
        let angles = [0.0, 0.4, 1.1, 2.0];
        let width = 46;
        let p = project(&sample, [1, n, n], &angles, width);
        for row in p.chunks(width) {
            // Through the center the chord is the diameter; the total is the area.
            let middle = 0.5 * (row[width / 2 - 1] + row[width / 2]) as f64;
            assert!((middle - 2.0 * r).abs() < 1.0, "{middle}");
            // Every ray's sum is conserved: the total is the disk's voxel count.
            let area: f64 = row.iter().map(|&v| v as f64).sum();
            let voxels: f64 = sample.iter().map(|&v| v as f64).sum();
            assert!((area - voxels).abs() < 1.0, "{area} vs {voxels}");
        }
    }

    #[test]
    fn a_uniform_projection_back_projects_evenly() {
        let (angles, width, shape) = ([0.0, 0.7, 1.9], 20, [1, 10, 10]);
        let rows = vec![1f32; angles.len() * width];
        let volume = back_project(&rows, &angles, width, shape);
        assert!(volume.iter().all(|&v| (v - 3.0).abs() < 1e-5));
    }

    #[test]
    fn cone_beam_converges_to_parallel_beam_at_large_sod() {
        let shape = [12, 16, 16];
        let mut sample = vec![0f32; voxel_count(shape)];
        for z in 3..9 {
            for y in 5..11 {
                for x in 5..11 {
                    sample[(z * 16 + y) * 16 + x] = 1.0;
                }
            }
        }
        let angles = [0.0, 0.5, 1.2, 2.1];
        let width = 26;
        let par = project(&sample, shape, &angles, width);
        let cone = project_cone(&sample, shape, &angles, shape[0], width, 1.0e6);
        let max_diff = par
            .iter()
            .zip(&cone)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.25, "max_diff={max_diff}");

        let bp_par = back_project(&par, &angles, width, shape);
        let bp_cone = back_project_cone(&cone, &angles, shape[0], width, shape, 1.0e6);
        let bp_diff = bp_par
            .iter()
            .zip(&bp_cone)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bp_diff < 0.5, "bp_diff={bp_diff}");
    }
}
