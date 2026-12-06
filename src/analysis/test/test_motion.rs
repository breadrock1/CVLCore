use opencv::core::{Mat, MatTraitConst, Rect, Scalar, CV_8UC1, CV_8UC3};
use opencv::imgproc::{rectangle, LINE_8};

use crate::analysis::{AnalysisError, MotionAnalyzer, MotionSettings};
use crate::core::CvlMat;

#[rstest::rstest]
fn test_first_frame_returns_none() {
    let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
        .expect("failed to create the motion analyzer");

    assert!(analyzer
        .update(&checkerboard(64, 8))
        .expect("failed to update the analyzer")
        .is_none());
}

#[rstest::rstest]
fn test_translation_detected() {
    let settings = MotionSettings {
        min_magnitude: 0.5,
        ..Default::default()
    };
    let mut analyzer = MotionAnalyzer::new(settings).expect("failed to create the motion analyzer");
    let first = checkerboard(64, 8);
    let second = shifted(&first, 3, 5);
    assert!(analyzer
        .update(&first)
        .expect("failed to update the first frame")
        .is_none());
    let motion = analyzer
        .update(&second)
        .expect("failed to update the second frame")
        .expect("motion is missing");
    assert!((motion.mean_dx - 3.0).abs() <= 1.0, "dx={}", motion.mean_dx);
    assert!((motion.mean_dy - 5.0).abs() <= 1.0, "dy={}", motion.mean_dy);
    assert!((motion.angle_rad - (5.0f64).atan2(3.0)).abs() <= 0.2);
    assert!(motion.speed_px_per_frame > 0.0);
    assert!(motion.valid_ratio > 0.0);
}

#[rstest::rstest]
fn test_static_scene_is_zero() {
    let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
        .expect("failed to create the motion analyzer");
    let frame = checkerboard(64, 8);
    assert!(analyzer
        .update(&frame)
        .expect("failed to update the first frame")
        .is_none());
    let motion = analyzer
        .update(&frame)
        .expect("failed to update the second frame")
        .expect("motion is missing");
    assert!(motion.speed_px_per_frame < 0.1);
}

#[rstest::rstest]
fn test_scale_multiplies_translation() {
    let settings = MotionSettings {
        scale: 2.0,
        ..Default::default()
    };
    let mut analyzer = MotionAnalyzer::new(settings).expect("failed to create the motion analyzer");
    let first = checkerboard(64, 8);
    let second = shifted(&first, 3, 5);
    assert!(analyzer
        .update(&first)
        .expect("failed to update the first frame")
        .is_none());
    let motion = analyzer
        .update(&second)
        .expect("failed to update the second frame")
        .expect("motion is missing");
    assert!((motion.mean_dx - 6.0).abs() <= 2.0, "dx={}", motion.mean_dx);
    assert!(
        (motion.mean_dy - 10.0).abs() <= 2.0,
        "dy={}",
        motion.mean_dy
    );
}

#[rstest::rstest]
fn test_geometry_change_restarts() {
    let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
        .expect("failed to create the motion analyzer");
    assert!(analyzer
        .update(&checkerboard(32, 8))
        .expect("failed to update the first frame")
        .is_none());
    assert!(analyzer
        .update(&checkerboard(16, 8))
        .expect("failed to update the resized frame")
        .is_none());
    assert!(analyzer
        .update(&shifted(&checkerboard(16, 8), 2, 2))
        .expect("failed to update the shifted frame")
        .is_some());
}

#[rstest::rstest]
fn test_reset_drops_previous() {
    let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
        .expect("failed to create the motion analyzer");
    assert!(analyzer
        .update(&checkerboard(32, 8))
        .expect("failed to update before reset")
        .is_none());
    analyzer.reset();
    assert!(analyzer
        .update(&checkerboard(32, 8))
        .expect("failed to update after reset")
        .is_none());
}

#[rstest::rstest]
fn test_set_settings_drops_previous() {
    let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
        .expect("failed to create the motion analyzer");
    assert!(analyzer
        .update(&checkerboard(32, 8))
        .expect("failed to update before settings change")
        .is_none());
    analyzer
        .set_settings(MotionSettings::default())
        .expect("failed to replace motion settings");
    assert!(analyzer
        .update(&checkerboard(32, 8))
        .expect("failed to update after settings change")
        .is_none());
}

#[rstest::rstest]
#[case(MotionSettings {
        winsize: 4,
        ..Default::default()
    })]
#[case(MotionSettings {
        levels: 0,
        ..Default::default()
    })]
#[case(MotionSettings {
        scale: 0.0,
        ..Default::default()
    })]
#[case(MotionSettings {
        poly_n: 0,
        ..Default::default()
    })]
#[case(MotionSettings {
        min_magnitude: -1.0,
        ..Default::default()
    })]
fn test_invalid_settings_are_errors(#[case] settings: MotionSettings) {
    assert!(matches!(
        MotionAnalyzer::new(settings),
        Err(AnalysisError::InvalidOptions(_))
    ));
}

#[rstest::rstest]
fn test_non_grayscale_and_empty_input_are_errors() {
    let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
        .expect("failed to create the motion analyzer");
    let color = CvlMat::new(
        Mat::new_rows_cols_with_default(8, 8, CV_8UC3, Scalar::all(0.0))
            .expect("failed to create a color Mat"),
    );
    assert!(matches!(
        analyzer.update(&color),
        Err(AnalysisError::UnsupportedInput(_))
    ));
    assert!(matches!(
        analyzer.update(&CvlMat::default()),
        Err(AnalysisError::UnsupportedInput(_))
    ));
}

#[rstest::rstest]
fn test_default_settings_values() {
    let settings = MotionSettings::default();
    assert_eq!(
        (settings.pyr_scale, settings.levels, settings.winsize),
        (0.5, 3, 15)
    );
    assert_eq!((settings.min_magnitude, settings.scale), (0.5, 1.0));
}

fn checkerboard(size: i32, cell: i32) -> CvlMat {
    let mut mat = Mat::new_rows_cols_with_default(size, size, CV_8UC1, Scalar::all(0.0))
        .expect("failed to create a checkerboard Mat");
    for row in 0..size / cell {
        for col in 0..size / cell {
            if (row + col) % 2 == 0 {
                rectangle(
                    &mut mat,
                    Rect::new(col * cell, row * cell, cell, cell),
                    Scalar::all(255.0),
                    -1,
                    LINE_8,
                    0,
                )
                .expect("failed to draw a checkerboard cell");
            }
        }
    }
    CvlMat::new(mat)
}

fn shifted(src: &CvlMat, dx: i32, dy: i32) -> CvlMat {
    let rows = src.rows();
    let cols = src.columns();
    let mut dst = Mat::new_rows_cols_with_default(rows, cols, CV_8UC1, Scalar::all(0.0))
        .expect("failed to create a shifted Mat");
    let src_roi = Mat::roi(src.frame(), Rect::new(0, 0, cols - dx, rows - dy))
        .expect("failed to create the source ROI");
    let mut dst_roi = Mat::roi_mut(&mut dst, Rect::new(dx, dy, cols - dx, rows - dy))
        .expect("failed to create the destination ROI");
    src_roi
        .copy_to(&mut dst_roi)
        .expect("failed to copy the shifted region");
    CvlMat::new(dst)
}
