pub mod clash;
pub mod hud;
pub mod replay;
pub mod vision;

pub use clash::{detect_red_coin_ratio, parse_clash_label};
pub use hud::{parse_fraction_pair, parse_signed_int};
pub use replay::{
    run_replay_suite, ExpectedAllyAction, ReplayCaseResult, ReplayReport, ReplayScenario, ReplaySuite,
};
pub use vision::{analyze_rgb_rois, classify_sin_rois, RoiRect, RoiVisualMetrics, SinColorClassification};

#[cfg(test)]
mod tests {
    use super::*;
    use aalc_knowledge::{ClashOutcome, KnowledgeBase, Sin};

    #[test]
    fn parses_clash_labels_and_detects_red_coins() {
        assert_eq!(parse_clash_label("拼点 占优"), Some(ClashOutcome::Dominating));
        assert_eq!(parse_clash_label("Hopeless"), Some(ClashOutcome::Hopeless));
        assert_eq!(parse_signed_int("SP: -25"), Some(-25));
        assert_eq!(parse_fraction_pair("参战人数 6/12"), Some((6, 12)));

        // 2 red pixels + 2 neutral gray pixels
        let rgb = [
            220u8, 30, 30, // red
            210, 40, 40, // red
            120, 120, 120, // gray
            50, 50, 50, // dark
        ];
        let ratio = detect_red_coin_ratio(&rgb, 2, 2).unwrap();
        assert!((ratio - 0.5).abs() < 1e-5);
    }

    #[test]
    fn batch_roi_vision_detects_red_coin_green_hp_and_amber() {
        // 4x1 RGB strip: [red, green, amber, dark]
        let rgb = [
            230u8, 25, 25,
            30, 210, 40,
            235, 165, 30,
            20, 20, 20,
        ];
        let rois = [
            RoiRect { x: 0, y: 0, w: 1, h: 1 },
            RoiRect { x: 1, y: 0, w: 1, h: 1 },
            RoiRect { x: 2, y: 0, w: 1, h: 1 },
        ];
        let metrics = analyze_rgb_rois(&rgb, 4, 1, &rois).unwrap();
        assert_eq!(metrics.len(), 3);
        assert!((metrics[0].red_coin_ratio - 1.0).abs() < 1e-5);
        assert!((metrics[1].green_hp_ratio - 1.0).abs() < 1e-5);
        assert!((metrics[2].amber_ratio - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sin_classifier_distinguishes_all_seven_sins() {
        // 8x1 strip: Wrath, Lust, Sloth, Gluttony, Gloom, Pride, Envy, neutral dark gray
        let rgb = [
            230u8, 30, 30,
            235, 115, 25,
            230, 200, 30,
            45, 200, 60,
            30, 195, 225,
            35, 75, 225,
            165, 45, 220,
            40, 40, 40,
        ];
        let rois: Vec<RoiRect> = (0..8).map(|x| RoiRect { x, y: 0, w: 1, h: 1 }).collect();
        let classes = classify_sin_rois(&rgb, 8, 1, &rois).unwrap();
        let expected = [
            Some(Sin::Wrath),
            Some(Sin::Lust),
            Some(Sin::Sloth),
            Some(Sin::Gluttony),
            Some(Sin::Gloom),
            Some(Sin::Pride),
            Some(Sin::Envy),
            None,
        ];
        for (got, exp) in classes.iter().zip(expected.iter()) {
            assert_eq!(got.sin, *exp);
        }
    }

    #[test]
    fn replay_suite_runs_empty_and_reports_zero_failures() {
        let report = run_replay_suite(&ReplaySuite::default(), &KnowledgeBase::default());
        assert_eq!(report.total, 0);
        assert_eq!(report.failed, 0);
    }
}
