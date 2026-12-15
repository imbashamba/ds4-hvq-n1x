// Negative depth reserves the requested graph and lets the chat template
// route direct requests to a stock pass within the same model owner.
fn parse(depth: &str, omega: &str) -> Option<(i32, f32)> {
    let passes = match depth {
        "1" => 1,
        "2" => 2,
        "3" => 3,
        "4" => 4,
        "auto" => -2,
        "auto3" => -3,
        "auto4" => -4,
        _ => return None,
    };
    let cd = omega.parse::<f32>().ok()?;
    if !(0.0..=1.0).contains(&cd) || (passes == 1 && cd != 0.0) {
        return None;
    }
    Some((passes, cd))
}

#[no_mangle]
unsafe extern "C" fn n1x_qfn_depth(omega: *mut f32) -> i32 {
    let depth = std::env::var("DS4_QFN_PASSES").unwrap_or_else(|_| "1".into());
    let cd = std::env::var("DS4_QFN_LOOP_CD").unwrap_or_else(|_| "0".into());
    let Some((passes, value)) = parse(&depth, &cd) else {
        return 0;
    };
    unsafe { *omega = value };
    passes
}

#[test]
fn qfn_depth_contract() {
    for (mode, n) in [
        ("1", 1),
        ("2", 2),
        ("3", 3),
        ("4", 4),
        ("auto", -2),
        ("auto3", -3),
        ("auto4", -4),
    ] {
        assert_eq!(parse(mode, "0"), Some((n, 0.0)));
    }
    assert_eq!(parse("auto", "0.15"), Some((-2, 0.15)));
    for (depth, cd) in [("1", "0.15"), ("5", "0"), ("2", "NaN"), ("3", "-1")] {
        assert_eq!(parse(depth, cd), None);
    }
}
