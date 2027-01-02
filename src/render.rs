//! CPU 4-view diagnostic rasterizer: orthographic, z-buffered, screen-space AO.
//! Layout: FRONT | RIGHT over TOP | ISO, all at one shared scale.

use crate::mesh::{bounds, Part};
use glam::{DVec3, Vec3};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use rayon::prelude::*;
use std::fs::File;
use std::io::BufWriter;

const BACKGROUND: [u8; 3] = [24, 26, 31];
const PALETTE: [[f32; 3]; 5] = [
    [190.0, 198.0, 212.0],
    [214.0, 170.0, 130.0],
    [140.0, 196.0, 178.0],
    [196.0, 160.0, 214.0],
    [210.0, 204.0, 140.0],
];

struct View {
    label: &'static str,
    right: DVec3,
    up: DVec3,
    forward: DVec3,
}

fn view(label: &'static str, forward: DVec3) -> View {
    let forward = forward.normalize();
    // Looking straight down, world Z cannot serve as "up", so fix the right axis.
    let right = if forward.z.abs() > 0.999 {
        DVec3::X
    } else {
        forward.cross(DVec3::Z).normalize()
    };
    View { label, right, up: right.cross(forward), forward }
}

fn views() -> [View; 4] {
    [
        view("FRONT", DVec3::Y),
        view("RIGHT", DVec3::NEG_X),
        view("TOP", DVec3::NEG_Z),
        view("ISO", DVec3::new(-1.0, 1.0, -1.0)),
    ]
}

struct Tile {
    rgb: Vec<u8>,
    covered: usize,
}

fn render_view(parts: &[Part], v: &View, center: DVec3, scale: f64, size: usize) -> Tile {
    let n = size * size;
    let mut depth = vec![f32::INFINITY; n];
    let mut normal = vec![Vec3::ZERO; n];
    let mut color = vec![[0.0f32; 3]; n];
    let light = (-v.forward + v.up * 0.6 - v.right * 0.45).normalize();
    let half = size as f64 * 0.5;

    for (pi, part) in parts.iter().enumerate() {
        if !part.visibility.viewport {
            continue;
        }
        for face in &part.mesh.faces {
            let world = part.corners(face);
            let cross = (world[1] - world[0]).cross(world[2] - world[0]);
            let Some(mut nrm) = cross.try_normalize() else { continue };
            if nrm.dot(v.forward) > 0.0 {
                nrm = -nrm; // two-sided lighting
            }
            let shade = (0.36 + 0.64 * nrm.dot(light).max(0.0)) as f32;
            let rgb = PALETTE[pi % PALETTE.len()].map(|c| c * shade);
            let [a, b, c] = world.map(|p| {
                let q = p - center;
                DVec3::new(
                    half + q.dot(v.right) * scale,
                    half - q.dot(v.up) * scale,
                    q.dot(v.forward),
                )
            });
            let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            if area.abs() < 1e-9 {
                continue;
            }
            let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as usize;
            let x1 = (a.x.max(b.x).max(c.x).ceil().max(0.0) as usize).min(size);
            let y0 = a.y.min(b.y).min(c.y).floor().max(0.0) as usize;
            let y1 = (a.y.max(b.y).max(c.y).ceil().max(0.0) as usize).min(size);
            for y in y0..y1 {
                let py = y as f64 + 0.5;
                for x in x0..x1 {
                    let px = x as f64 + 0.5;
                    let w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
                    let w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9 {
                        continue;
                    }
                    let z = (w0 * a.z + w1 * b.z + w2 * c.z) as f32;
                    let i = y * size + x;
                    if z < depth[i] {
                        depth[i] = z;
                        normal[i] = nrm.as_vec3();
                        color[i] = rgb;
                    }
                }
            }
        }
    }

    // Post-process: ambient occlusion plus silhouette and crease lines.
    let px_world = (1.0 / scale) as f32;
    let at = |x: isize, y: isize| -> f32 {
        if x < 0 || y < 0 || x >= size as isize || y >= size as isize {
            f32::INFINITY
        } else {
            depth[y as usize * size + x as usize]
        }
    };
    let mut rgb = Vec::with_capacity(n * 3);
    let mut covered = 0;
    for y in 0..size as isize {
        for x in 0..size as isize {
            let i = y as usize * size + x as usize;
            let d = depth[i];
            if !d.is_finite() {
                rgb.extend_from_slice(&BACKGROUND);
                continue;
            }
            covered += 1;

            // Opposite-sample pairs: flat slopes cancel out, concavities do not.
            let mut occlusion = 0.0f32;
            for r in [3isize, 6, 9, 12] {
                let reach = r as f32 * px_world;
                for (dx, dy) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                    let a = at(x + dx * r, y + dy * r);
                    let b = at(x - dx * r, y - dy * r);
                    let concave = d - (a + b) * 0.5;
                    if a.is_finite() && b.is_finite() {
                        // Fade out large gaps so distant objects cast no halo.
                        let falloff = (2.0 - concave / reach).clamp(0.0, 1.0);
                        occlusion += (concave / reach).clamp(0.0, 1.0) * falloff;
                    }
                }
            }
            let ao = 1.0 - (occlusion / 16.0 * 1.5).min(0.55);

            let sides = [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)];
            let silhouette = sides.iter().any(|s| !s.is_finite());
            let jump = !silhouette
                && ((sides[0] + sides[1] - 2.0 * d).abs() > 4.0 * px_world
                    || (sides[2] + sides[3] - 2.0 * d).abs() > 4.0 * px_world);
            let crease = !silhouette
                && (normal[i].dot(normal[i + 1]) < 0.85 || normal[i].dot(normal[i + size]) < 0.85);
            let ink = if silhouette || jump || crease { 0.35 } else { 1.0 };
            rgb.extend(color[i].map(|c| (c * ao * ink) as u8));
        }
    }
    Tile { rgb, covered }
}

/// 5x7 bitmap glyphs, only the letters the view labels need.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'N' => [17, 25, 25, 21, 19, 19, 17],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        _ => [0; 7],
    }
}

fn draw_label(img: &mut [u8], width: usize, size: usize, ox: usize, oy: usize, text: &str) {
    let max_x = ox + size;
    let max_y = oy + size;
    for (ci, ch) in text.chars().enumerate() {
        for (row, bits) in glyph(ch).iter().enumerate() {
            for col in 0..5 {
                if bits & (16 >> col) == 0 {
                    continue;
                }
                for (sx, sy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let x = ox + 10 + ci * 12 + col * 2 + sx;
                    let y = oy + 10 + row * 2 + sy;
                    if x < max_x && y < max_y {
                        let i = (y * width + x) * 3;
                        if i + 3 <= img.len() {
                            img[i..i + 3].copy_from_slice(&[150, 158, 175]);
                        }
                    }
                }
            }
        }
    }
}

/// Writes the tiled PNG and returns the percentage of pixels covered by geometry.
pub fn snapshot(parts: &[Part], size: usize, path: &str) -> Result<f64, String> {
    if !(16..=4096).contains(&size) {
        return Err(format!("snapshot tile size must be between 16 and 4096, got {size}"));
    }
    let views = views();
    let visible_iter = || parts.iter().filter(|p| p.visibility.viewport);
    let (lo, hi) = bounds(visible_iter().flat_map(|p| p.world_positions()));
    let center = if lo.is_finite() && hi.is_finite() {
        (lo + hi) * 0.5
    } else {
        DVec3::ZERO
    };

    let mut extent = 1e-9f64;
    for v in &views {
        for p in visible_iter().flat_map(|p| p.world_positions()) {
            let q = p - center;
            extent = extent.max(q.dot(v.right).abs()).max(q.dot(v.up).abs());
        }
    }
    let scale = size as f64 * 0.42 / extent;

    let tiles: Vec<Tile> = views
        .par_iter()
        .map(|v| render_view(parts, v, center, scale, size))
        .collect();

    let width = size * 2;
    let mut img = vec![0u8; width * width * 3];
    for (k, tile) in tiles.iter().enumerate() {
        let (ox, oy) = ((k % 2) * size, (k / 2) * size);
        for y in 0..size {
            let dst = ((oy + y) * width + ox) * 3;
            img[dst..dst + size * 3].copy_from_slice(&tile.rgb[y * size * 3..(y + 1) * size * 3]);
        }
    }
    for i in 0..width {
        for (x, y) in [(i, size), (size, i)] {
            let p = (y * width + x) * 3;
            img[p..p + 3].copy_from_slice(&[60, 65, 76]);
        }
    }
    for (k, v) in views.iter().enumerate() {
        draw_label(&mut img, width, size, (k % 2) * size, (k / 2) * size, v.label);
    }

    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create directory '{}': {e}", parent.display()))?;
        }
    }
    let file = File::create(path).map_err(|e| format!("cannot create '{path}': {e}"))?;
    PngEncoder::new_with_quality(BufWriter::new(file), CompressionType::Fast, FilterType::Up)
        .write_image(&img, width as u32, width as u32, ExtendedColorType::Rgb8)
        .map_err(|e| format!("cannot write '{path}': {e}"))?;

    let covered: usize = tiles.iter().map(|t| t.covered).sum();
    Ok(100.0 * covered as f64 / (4 * size * size) as f64)
}
