pub fn parse_signed_int(text: &str) -> Option<i32> {
    let cleaned = text.trim();
    let bytes = cleaned.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch == '+' || ch == '-' || ch.is_ascii_digit() {
            let start = i;
            if ch == '+' || ch == '-' {
                i += 1;
            }
            let dstart = i;
            while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                i += 1;
            }
            if i > dstart {
                if let Ok(val) = cleaned[start..i].parse::<i32>() {
                    return Some(val);
                }
            }
            continue;
        }
        i += 1;
    }
    None
}

pub fn parse_fraction_pair(text: &str) -> Option<(u32, u32)> {
    let normalized = text.replace(' ', "");
    let (left, right) = normalized.split_once('/')?;
    let ldigits: String = left.chars().rev().take_while(|c| c.is_ascii_digit()).collect::<String>().chars().rev().collect();
    let rdigits: String = right.chars().take_while(|c| c.is_ascii_digit()).collect();
    let a = ldigits.parse::<u32>().ok()?;
    let b = rdigits.parse::<u32>().ok()?;
    Some((a, b))
}
