use aalc_knowledge::ClashOutcome;

pub fn parse_clash_label(text: &str) -> Option<ClashOutcome> {
    ClashOutcome::from_str_fuzzy(text)
}

pub fn detect_red_coin_ratio(rgb: &[u8], width: usize, height: usize) -> Result<f32, String> {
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
    if expected == 0 {
        return Ok(0.0);
    }

    let mut red_pixels = 0usize;
    for chunk in rgb.chunks_exact(3) {
        let (r, g, b) = (chunk[0], chunk[1], chunk[2]);
        if r >= 175 && g <= 95 && b <= 95 && r.saturating_sub(g) >= 85 && r.saturating_sub(b) >= 85 {
            red_pixels += 1;
        }
    }
    Ok((red_pixels as f32) / ((width * height) as f32))
}
