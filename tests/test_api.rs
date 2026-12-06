mod common;
use common::load_resource_frames;

use cvlcore::analysis::MotionSettings;
use cvlcore::{
    ChainStage, ColorBounds, CvlMat, ProcessingError, ProcessingSettings, Roi, Statistic,
};
use opencv::core::{Mat, MatTraitConst, Rect, Scalar, CV_8UC3};
use opencv::imgproc::{rectangle, LINE_8};
use rstest::{fixture, rstest};

#[fixture]
fn frames() -> Vec<Mat> {
    load_resource_frames()
}

macro_rules! process {
    ($chain:expr, $frame:expr) => {
        $chain
            .with_frame($frame)
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic()
    };
}

#[rstest]
fn test_chain_full_pass(frames: Vec<Mat>) {
    let mut chain = ChainStage::default();
    let mut results = 0;
    for (index, frame) in frames.into_iter().enumerate() {
        let frame_no = index + 1;
        let result = process!(chain, CvlMat::new(frame));
        match result.get_result() {
            Ok(mat) => {
                assert!(frame_no >= 5);
                results += 1;
                assert_eq!(mat.channels(), 4);
                assert_eq!(mat.dims(), 2);
            }
            Err(err) => assert!(matches!(err, ProcessingError::NotEnoughFrames)),
        }
    }
    assert_eq!(results, 11);
    assert!(!chain.statistics().is_empty());
}

#[rstest]
fn test_chain_warmup_and_rolling_dispersion(frames: Vec<Mat>) {
    let mut chain = ChainStage::default();
    for (index, frame) in frames.into_iter().enumerate() {
        let frame_no = index + 1;
        let result = process!(chain, CvlMat::new(frame));

        if frame_no < 5 {
            assert!(matches!(
                result.get_result(),
                Err(ProcessingError::NotEnoughFrames)
            ));
        } else {
            assert!(result.get_result().is_ok());
        }
        if frame_no < 9 {
            assert!(result.dispersion().is_none());
        } else {
            let dispersion = result.dispersion().expect("dispersion after warm-up");
            for channel in [
                dispersion.ch1,
                dispersion.ch2,
                dispersion.ch3,
                dispersion.ch4,
            ] {
                assert!(channel.is_finite() && channel >= 0.0);
            }
        }
        assert!(result.statistics().len() <= 5);
    }
    assert_eq!(chain.statistics().len(), 5);
}

#[rstest]
fn test_chain_custom_window(frames: Vec<Mat>) {
    let settings = ProcessingSettings {
        frames_count: 2,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    for (index, frame) in frames.into_iter().enumerate() {
        let frame_no = index + 1;
        let result = process!(chain, CvlMat::new(frame));
        if frame_no < 2 {
            assert!(result.get_result().is_err());
        } else {
            assert!(result.get_result().is_ok());
        }
        if frame_no >= 3 {
            assert!(result.dispersion().is_some());
        }
    }
}

fn bgr_frame(rows: i32, cols: i32) -> CvlMat {
    CvlMat::new(
        Mat::new_rows_cols_with_default(rows, cols, CV_8UC3, Scalar::all(0.0))
            .expect("failed to create a BGR frame"),
    )
}

#[rstest]
fn test_chain_recovers_after_empty_frame(frames: Vec<Mat>) {
    let mut chain = ChainStage::default();
    for frame in frames.iter().take(5) {
        let _ = process!(chain, CvlMat::new(frame.clone()));
    }
    let bad = process!(chain, CvlMat::default());
    assert!(bad.get_result().is_err());

    let good = process!(chain, CvlMat::new(frames[5].clone()));
    assert!(good.get_result().is_ok());
}

#[rstest]
fn test_chain_recovers_after_resolution_change() {
    let mut chain = ChainStage::default();
    for _ in 0..4 {
        let _ = process!(chain, bgr_frame(8, 8));
    }
    let ready = process!(chain, bgr_frame(8, 8));
    assert!(ready.get_result().is_ok());

    let first_new = process!(chain, bgr_frame(12, 12));
    assert!(matches!(
        first_new.get_result(),
        Err(ProcessingError::NotEnoughFrames)
    ));

    let mut ok_after = false;
    for _ in 0..8 {
        let result = process!(chain, bgr_frame(12, 12));
        ok_after |= result.get_result().is_ok();
    }
    assert!(ok_after, "processing must recover after resolution change");
}

#[rstest]
fn test_with_settings_resets_history(frames: Vec<Mat>) {
    let mut chain = ChainStage::default();
    let mut last = None;
    for frame in frames.iter().take(9) {
        let result = process!(chain, CvlMat::new(frame.clone()));
        last = Some(result.dispersion().is_some());
    }
    assert_eq!(last, Some(true));

    chain.with_settings(ProcessingSettings::default());
    assert!(chain.statistics().is_empty());
    assert!(chain.dispersion().is_none());

    let after = process!(chain, CvlMat::new(frames[9].clone()));
    assert!(matches!(
        after.get_result(),
        Err(ProcessingError::NotEnoughFrames)
    ));
}

#[rstest]
fn test_reset_keeps_settings(frames: Vec<Mat>) {
    let settings = ProcessingSettings {
        frames_count: 2,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    for frame in frames.iter().take(3) {
        let _ = process!(chain, CvlMat::new(frame.clone()));
    }
    assert!(!chain.statistics().is_empty());

    chain.reset();
    assert!(chain.statistics().is_empty());
    assert!(chain.dispersion().is_none());

    let mut ok_after_reset = false;
    for frame in frames.iter().take(2) {
        let result = process!(chain, CvlMat::new(frame.clone()));
        ok_after_reset |= result.get_result().is_ok();
    }
    assert!(ok_after_reset, "reset must keep frames_count = 2");
}

#[rstest]
fn test_reduce_abs_respects_is_reduced_abs_false(frames: Vec<Mat>) {
    let settings = ProcessingSettings {
        frames_count: 2,
        is_reduced_abs: false,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let mut ok = false;
    for frame in frames.into_iter().take(2) {
        let result = process!(chain, CvlMat::new(frame));
        ok |= result.get_result().is_ok();
    }
    assert!(ok);
}

#[rstest]
#[case(1, true)]
#[case(0, false)]
fn test_single_frame_window(
    frames: Vec<Mat>,
    #[case] frames_count: usize,
    #[case] recursive: bool,
) {
    let settings = ProcessingSettings {
        frames_count,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let frame = frames
        .into_iter()
        .next()
        .expect("there are no fixture frames");
    let stage = chain
        .with_frame(CvlMat::new(frame))
        .process()
        .grayscale()
        .canny();
    let reduced = if recursive {
        stage.reduce_abs_recursively()
    } else {
        stage.reduce_abs()
    };
    let result = reduced.vibration().statistic();
    assert!(result.get_result().is_ok());
}

#[rstest]
fn test_chain_reuse_many_frames_is_stable(frames: Vec<Mat>) {
    let mut chain = ChainStage::default();
    for frame in frames.iter().cycle().take(60) {
        let result = process!(chain, CvlMat::new(frame.clone()));
        if let Ok(mat) = result.get_result() {
            assert_eq!((mat.channels(), mat.dims()), (4, 2));
        }
    }
    assert_eq!(chain.statistics().len(), 5);
}

fn moving_square_frame(size: i32, offset: i32) -> CvlMat {
    let mut mat = Mat::new_rows_cols_with_default(size, size, CV_8UC3, Scalar::all(0.0))
        .expect("failed to create a moving-square frame");
    rectangle(
        &mut mat,
        Rect::new(offset, offset, 10, 10),
        Scalar::all(255.0),
        -1,
        LINE_8,
        0,
    )
    .expect("failed to draw the moving square");
    CvlMat::new(mat)
}

fn two_squares_frame(size: i32, offset: i32) -> CvlMat {
    let mut mat = Mat::new_rows_cols_with_default(size, size, CV_8UC3, Scalar::all(0.0))
        .expect("failed to create a two-squares frame");
    rectangle(
        &mut mat,
        Rect::new(offset, offset, 10, 10),
        Scalar::all(255.0),
        -1,
        LINE_8,
        0,
    )
    .expect("failed to draw the first square");
    rectangle(
        &mut mat,
        Rect::new(size - 10 - offset, offset, 10, 10),
        Scalar::all(255.0),
        -1,
        LINE_8,
        0,
    )
    .expect("failed to draw the second square");
    CvlMat::new(mat)
}

fn statistic_sum(statistic: &Statistic) -> u32 {
    statistic.ch1 as u32 + statistic.ch2 as u32 + statistic.ch3 as u32 + statistic.ch4 as u32
}

#[rstest]
#[case(Roi::new(0, 0, 10, 10), true)]
#[case(Roi::new(30, 30, 10, 10), false)]
#[case(Roi::new(0, 0, 0, 10), false)]
#[case(Roi::new(-1, 0, 10, 10), false)]
#[case(Roi::new(i32::MAX, 0, 1, 1), false)]
#[case(Roi::new(0, i32::MAX, 1, 1), false)]
fn test_roi_validation(#[case] roi: Roi, #[case] expected: bool) {
    assert_eq!(roi.is_valid_for(32, 32), expected);
}

#[rstest]
fn test_invalid_roi_is_error() {
    let settings = ProcessingSettings {
        roi: Some(Roi::new(30, 30, 10, 10)),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let result = process!(chain, moving_square_frame(32, 0));
    assert!(matches!(
        result.get_result(),
        Err(ProcessingError::InvalidRoi)
    ));
}

#[rstest]
#[case(None)]
#[case(Some(0.5))]
fn test_roi_returns_full_frame_with_zeros_outside(#[case] downscale: Option<f64>) {
    let settings = ProcessingSettings {
        roi: Some(Roi::new(0, 0, 16, 16)),
        downscale,
        neighbours: 1,
        window_size: 1,
        color_bounds: ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);

    let mut saw_ok = false;
    for offset in 0..6 {
        let result = process!(chain, moving_square_frame(32, offset));
        let Ok(mat) = result.get_result() else {
            continue;
        };
        saw_ok = true;
        assert_eq!((mat.rows(), mat.columns()), (32, 32));

        let outside = Mat::roi(mat.frame(), Rect::new(16, 0, 16, 32))
            .expect("failed to extract the outside ROI");
        let outside_sum = opencv::core::sum_elems(&outside).expect("failed to sum the outside ROI");
        assert_eq!(outside_sum.0.iter().sum::<f64>(), 0.0);

        let inside = Mat::roi(mat.frame(), Rect::new(0, 0, 16, 16))
            .expect("failed to extract the inside ROI");
        let inside_sum = opencv::core::sum_elems(&inside).expect("failed to sum the inside ROI");
        assert!(inside_sum.0.iter().sum::<f64>() > 0.0);
    }
    assert!(saw_ok);
}

#[rstest]
fn test_get_result_before_frame_is_no_frame(frames: Vec<Mat>) {
    let chain = ChainStage::default();
    assert!(matches!(chain.get_result(), Err(ProcessingError::NoFrame)));

    let mut chain = ChainStage::default();
    let frame = frames
        .into_iter()
        .next()
        .expect("there are no fixture frames");
    let _ = process!(chain, CvlMat::new(frame));
    chain.reset();
    assert!(matches!(chain.get_result(), Err(ProcessingError::NoFrame)));
}

#[rstest]
fn test_downscale_keeps_full_frame_output(frames: Vec<Mat>) {
    let settings = ProcessingSettings {
        downscale: Some(0.5),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let (rows, cols) = (frames[0].rows(), frames[0].cols());
    let mut saw_ok = false;
    for frame in frames {
        let result = process!(chain, CvlMat::new(frame));
        if let Ok(mat) = result.get_result() {
            saw_ok = true;
            assert_eq!((mat.rows(), mat.columns()), (rows, cols));
        }
    }
    assert!(saw_ok);
}

#[rstest]
#[case(0.0)]
#[case(-1.0)]
#[case(1.5)]
fn test_invalid_downscale_is_error(#[case] factor: f64, frames: Vec<Mat>) {
    let settings = ProcessingSettings {
        downscale: Some(factor),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let frame = frames
        .into_iter()
        .next()
        .expect("there are no fixture frames");
    let result = process!(chain, CvlMat::new(frame));
    assert!(matches!(
        result.get_result(),
        Err(ProcessingError::InvalidDownscale)
    ));
}

#[rstest]
fn test_roi_statistics_cover_only_roi() {
    let full_settings = ProcessingSettings {
        neighbours: 1,
        window_size: 1,
        color_bounds: ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let roi_settings = ProcessingSettings {
        roi: Some(Roi::new(0, 0, 16, 16)),
        ..full_settings
    };

    let mut full_chain = ChainStage::default();
    full_chain.with_settings(full_settings);
    let mut roi_chain = ChainStage::default();
    roi_chain.with_settings(roi_settings);

    for offset in 0..6 {
        let _ = process!(full_chain, two_squares_frame(32, offset));
        let _ = process!(roi_chain, two_squares_frame(32, offset));
    }

    let full_statistic = full_chain.statistics().last().expect("full statistics");
    let roi_statistic = roi_chain.statistics().last().expect("roi statistics");
    assert!(statistic_sum(roi_statistic) > 0);
    assert!(statistic_sum(roi_statistic) < statistic_sum(full_statistic));
}

#[rstest]
fn test_explicit_roi_downscale_optical_stages() {
    let settings = ProcessingSettings {
        motion: MotionSettings {
            winsize: 5,
            levels: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);

    let mut saw_motion = false;
    let mut saw_ok = false;
    for offset in 0..6 {
        let result = chain
            .with_frame(moving_square_frame(64, offset))
            .process()
            .roi(Roi::new(0, 0, 32, 32))
            .grayscale()
            .downscale(0.5)
            .optical_flow()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();

        saw_motion |= result.motion().is_some();
        let Ok(mat) = result.get_result() else {
            continue;
        };
        saw_ok = true;
        assert_eq!((mat.rows(), mat.columns()), (64, 64));

        let outside = Mat::roi(mat.frame(), Rect::new(32, 0, 32, 64))
            .expect("failed to extract the outside ROI");
        let outside_sum = opencv::core::sum_elems(&outside).expect("failed to sum the outside ROI");
        assert_eq!(outside_sum.0.iter().sum::<f64>(), 0.0);
    }

    assert!(saw_ok);
    assert!(saw_motion, "optical flow must report motion after warm-up");
}

#[rstest]
fn test_explicit_invalid_roi_is_error() {
    let mut chain = ChainStage::default();
    let result = chain
        .with_frame(moving_square_frame(32, 0))
        .process()
        .roi(Roi::new(30, 30, 10, 10))
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(matches!(
        result.get_result(),
        Err(ProcessingError::InvalidRoi)
    ));
}

#[rstest]
fn test_explicit_invalid_downscale_is_error() {
    let mut chain = ChainStage::default();
    let result = chain
        .with_frame(moving_square_frame(32, 0))
        .process()
        .grayscale()
        .downscale(0.0)
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(matches!(
        result.get_result(),
        Err(ProcessingError::InvalidDownscale)
    ));
}

#[rstest]
fn test_downscale_scales_statistics() {
    let full_settings = ProcessingSettings {
        neighbours: 1,
        window_size: 1,
        color_bounds: ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let downscale_settings = ProcessingSettings {
        downscale: Some(0.5),
        ..full_settings
    };

    let mut full_chain = ChainStage::default();
    full_chain.with_settings(full_settings);
    let mut downscale_chain = ChainStage::default();
    downscale_chain.with_settings(downscale_settings);

    for offset in 0..9 {
        let _ = process!(full_chain, moving_square_frame(64, offset));
        let _ = process!(downscale_chain, moving_square_frame(64, offset));
    }

    let full_statistic = full_chain.statistics().last().expect("full statistics");
    let downscale_statistic = downscale_chain
        .statistics()
        .last()
        .expect("downscaled statistics");
    assert!(statistic_sum(full_statistic) > 0);
    assert!(statistic_sum(downscale_statistic) > 0);
    assert!(statistic_sum(downscale_statistic) < statistic_sum(full_statistic));

    let dispersion = downscale_chain.dispersion().expect("dispersion");
    for channel in [
        dispersion.ch1,
        dispersion.ch2,
        dispersion.ch3,
        dispersion.ch4,
    ] {
        assert!(channel.is_finite() && channel >= 0.0);
    }
}
