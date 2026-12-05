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

pub fn analyze_rgb_rois(
    rgb: &[u8],
    width: usize,
    height: usize,
    rois: &[RoiRect],
) -> Result<Vec<RoiVisualMetrics>, String> {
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

    let mut out = Vec::with_capacity(rois.len());
    for roi in rois {
        let x1 = roi.x.min(width);
        let y1 = roi.y.min(height);
        let x2 = roi.x.saturating_add(roi.w).min(width);
        let y2 = roi.y.saturating_add(roi.h).min(height);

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
