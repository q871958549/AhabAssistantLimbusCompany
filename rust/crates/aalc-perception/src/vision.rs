use aalc_knowledge::Sin;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RoiRect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RoiVisualMetrics {
    pub red_coin_ratio: f32,
    pub green_hp_ratio: f32,
    pub amber_ratio: f32,
    pub teal_ratio: f32,
    pub mean_luma: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SinColorClassification {
    pub sin: Option<Sin>,
    pub confidence: f32,
    pub mean_r: f32,
    pub mean_g: f32,
    pub mean_b: f32,
}

const ALL_SINS: [Sin; 7] = [
    Sin::Wrath,
    Sin::Lust,
    Sin::Sloth,
    Sin::Gluttony,
    Sin::Gloom,
    Sin::Pride,
    Sin::Envy,
];

fn validate_rgb_buffer(rgb: &[u8], width: usize, height: usize) -> Result<(), String> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    if rgb.len() != expected {
        return Err(format!(
            "expected {} RGB bytes for {}x{}, got {}",
            expected,
            width,
            height,
            rgb.len()
        ));
    }
    Ok(())
}

fn clamp_roi(roi: &RoiRect, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let x1 = roi.x.min(width);
    let y1 = roi.y.min(height);
    let x2 = roi.x.saturating_add(roi.w).min(width);
    let y2 = roi.y.saturating_add(roi.h).min(height);
    (x1, y1, x2, y2)
}

fn rgb_to_hue(r: u8, g: u8, b: u8) -> Option<f32> {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    if max_c < 60 || delta < 35 {
        return None;
    }
    let rf = f32::from(r);
    let gf = f32::from(g);
    let bf = f32::from(b);
    let df = f32::from(delta);
    let mut hue = if max_c == r {
        60.0 * (((gf - bf) / df).rem_euclid(6.0))
    } else if max_c == g {
        60.0 * ((bf - rf) / df + 2.0)
    } else {
        60.0 * ((rf - gf) / df + 4.0)
    };
    if hue < 0.0 {
        hue += 360.0;
    }
    Some(hue)
}

fn hue_to_sin_index(hue: f32) -> usize {
    if !(18.0..338.0).contains(&hue) {
        0 // Wrath
    } else if hue < 42.0 {
        1 // Lust
    } else if hue < 72.0 {
        2 // Sloth
    } else if hue < 155.0 {
        3 // Gluttony
    } else if hue < 208.0 {
        4 // Gloom
    } else if hue < 258.0 {
        5 // Pride
    } else {
        6 // Envy
    }
}

pub fn analyze_rgb_rois(
    rgb: &[u8],
    width: usize,
    height: usize,
    rois: &[RoiRect],
) -> Result<Vec<RoiVisualMetrics>, String> {
    validate_rgb_buffer(rgb, width, height)?;

    let mut out = Vec::with_capacity(rois.len());
    for roi in rois {
        let (x1, y1, x2, y2) = clamp_roi(roi, width, height);
        if x2 <= x1 || y2 <= y1 {
            out.push(RoiVisualMetrics::default());
            continue;
        }

        let mut red = 0usize;
        let mut green = 0usize;
        let mut amber = 0usize;
        let mut teal = 0usize;
        let mut luma_sum = 0.0_f64;
        let mut count = 0usize;

        for row in y1..y2 {
            let row_start = row * width * 3;
            for col in x1..x2 {
                let idx = row_start + col * 3;
                let (r, g, b) = (rgb[idx], rgb[idx + 1], rgb[idx + 2]);
                if r >= 175 && g <= 95 && b <= 95 && r.saturating_sub(g) >= 85 && r.saturating_sub(b) >= 85 {
                    red += 1;
                }
                if g >= 140 && g >= r.saturating_add(35) && g >= b.saturating_add(35) {
                    green += 1;
                }
                if r >= 190 && g >= 120 && b <= 90 {
                    amber += 1;
                }
                if g >= 170 && b >= 170 && r <= 110 {
                    teal += 1;
                }
                luma_sum += 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b);
                count += 1;
            }
        }

        let denom = count.max(1) as f32;
        out.push(RoiVisualMetrics {
            red_coin_ratio: (red as f32) / denom,
            green_hp_ratio: (green as f32) / denom,
            amber_ratio: (amber as f32) / denom,
            teal_ratio: (teal as f32) / denom,
            mean_luma: (luma_sum as f32) / denom,
        });
    }

    Ok(out)
}

pub fn classify_sin_rois(
    rgb: &[u8],
    width: usize,
    height: usize,
    rois: &[RoiRect],
) -> Result<Vec<SinColorClassification>, String> {
    validate_rgb_buffer(rgb, width, height)?;

    let mut out = Vec::with_capacity(rois.len());
    for roi in rois {
        let (x1, y1, x2, y2) = clamp_roi(roi, width, height);
        if x2 <= x1 || y2 <= y1 {
            out.push(SinColorClassification::default());
            continue;
        }

        let mut votes = [0usize; 7];
        let mut sat_count = 0usize;
        let mut count = 0usize;
        let mut r_sum = 0u64;
        let mut g_sum = 0u64;
        let mut b_sum = 0u64;

        for row in y1..y2 {
            let row_start = row * width * 3;
            for col in x1..x2 {
                let idx = row_start + col * 3;
                let (r, g, b) = (rgb[idx], rgb[idx + 1], rgb[idx + 2]);
                r_sum += u64::from(r);
                g_sum += u64::from(g);
                b_sum += u64::from(b);
                count += 1;
                if let Some(hue) = rgb_to_hue(r, g, b) {
                    votes[hue_to_sin_index(hue)] += 1;
                    sat_count += 1;
                }
            }
        }

        let denom = count.max(1) as f32;
        let mean_r = (r_sum as f32) / denom;
        let mean_g = (g_sum as f32) / denom;
        let mean_b = (b_sum as f32) / denom;

        let sat_ratio = (sat_count as f32) / denom;
        let (best_idx, &best_votes) = votes
            .iter()
            .enumerate()
            .max_by_key(|&(_, v)| *v)
            .unwrap_or((0, &0));
        let share = if sat_count > 0 {
            (best_votes as f32) / (sat_count as f32)
        } else {
            0.0
        };

        if sat_count > 0 && sat_ratio >= 0.08 && share >= 0.35 {
            out.push(SinColorClassification {
                sin: Some(ALL_SINS[best_idx]),
                confidence: share,
                mean_r,
                mean_g,
                mean_b,
            });
        } else {
            out.push(SinColorClassification {
                sin: None,
                confidence: 0.0,
                mean_r,
                mean_g,
                mean_b,
            });
        }
    }

    Ok(out)
}
