pub mod clash;
pub mod hud;
pub mod replay;

pub use clash::{detect_red_coin_ratio, parse_clash_label};
pub use hud::{parse_fraction_pair, parse_signed_int};
pub use replay::{
    run_replay_suite, ExpectedAllyAction, ReplayCaseResult, ReplayReport, ReplayScenario, ReplaySuite,
};

#[cfg(test)]
mod tests {
    use super::*;
    use aalc_knowledge::{ClashOutcome, KnowledgeBase};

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
    fn replay_suite_runs_empty_and_reports_zero_failures() {
        let report = run_replay_suite(&ReplaySuite::default(), &KnowledgeBase::default());
        assert_eq!(report.total, 0);
        assert_eq!(report.failed, 0);
    }
}
