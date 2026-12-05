mod common;
use common::load_resource_frames;
use cvlcore::{ChainStage, CvlMat};

#[test]
fn test_chain_full_pass() {
    let mut chain = ChainStage::default();
    let mut results = 0;
    for (index, frame) in load_resource_frames().into_iter().enumerate() {
        let frame_no = index + 1;
        let result = chain
            .with_frame(CvlMat::new(frame))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        match result.get_result() {
            Ok(mat) => {
                assert!(frame_no >= 5);
                results += 1;
                assert_eq!(mat.channels(), 4);
                assert_eq!(mat.dims(), 2);
            }
            Err(err) => assert!(matches!(err, cvlcore::ProcessingError::NotEnoughFrames)),
        }
    }
    assert_eq!(results, 11);
    assert!(!chain.statistics().is_empty());
}

#[test]
fn test_chain_warmup_and_rolling_dispersion() {
    let frames = load_resource_frames();
    let mut chain = ChainStage::default();
    for (index, frame) in frames.into_iter().enumerate() {
        let frame_no = index + 1;
        let result = chain
            .with_frame(CvlMat::new(frame))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();

        if frame_no < 5 {
            assert!(matches!(
                result.get_result(),
                Err(cvlcore::ProcessingError::NotEnoughFrames)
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

#[test]
fn test_chain_custom_window() {
    let settings = cvlcore::ProcessingSettings {
        frames_count: 2,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    for (index, frame) in load_resource_frames().into_iter().enumerate() {
        let frame_no = index + 1;
        let result = chain
            .with_frame(CvlMat::new(frame))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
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
    use opencv::core::{Mat, Scalar, CV_8UC3};
    CvlMat::new(Mat::new_rows_cols_with_default(rows, cols, CV_8UC3, Scalar::all(0.0)).unwrap())
}

#[test]
fn test_chain_recovers_after_empty_frame() {
    let mut chain = ChainStage::default();
    let frames = load_resource_frames();
    for frame in frames.iter().take(5) {
        let _ = chain
            .with_frame(CvlMat::new(frame.clone()))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
    }
    let bad = chain
        .with_frame(CvlMat::default())
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(bad.get_result().is_err());

    let good = chain
        .with_frame(CvlMat::new(frames[5].clone()))
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(good.get_result().is_ok());
}

#[test]
fn test_chain_recovers_after_resolution_change() {
    let mut chain = ChainStage::default();
    for _ in 0..4 {
        let _ = chain
            .with_frame(bgr_frame(8, 8))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
    }
    let ready = chain
        .with_frame(bgr_frame(8, 8))
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(ready.get_result().is_ok());

    let first_new = chain
        .with_frame(bgr_frame(12, 12))
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(matches!(
        first_new.get_result(),
        Err(cvlcore::ProcessingError::NotEnoughFrames)
    ));

    let mut ok_after = false;
    for _ in 0..8 {
        let result = chain
            .with_frame(bgr_frame(12, 12))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        ok_after |= result.get_result().is_ok();
    }
    assert!(ok_after, "processing must recover after resolution change");
}

#[test]
fn test_with_settings_resets_history() {
    let mut chain = ChainStage::default();
    let frames = load_resource_frames();
    let mut last = None;
    for frame in frames.iter().take(9) {
        let result = chain
            .with_frame(CvlMat::new(frame.clone()))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        last = Some(result.dispersion().is_some());
    }
    assert_eq!(last, Some(true));

    chain.with_settings(cvlcore::ProcessingSettings::default());
    assert!(chain.statistics().is_empty());
    assert!(chain.dispersion().is_none());

    let after = chain
        .with_frame(CvlMat::new(frames[9].clone()))
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(matches!(
        after.get_result(),
        Err(cvlcore::ProcessingError::NotEnoughFrames)
    ));
}

#[test]
fn test_reset_keeps_settings() {
    let settings = cvlcore::ProcessingSettings {
        frames_count: 2,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    for frame in load_resource_frames().into_iter().take(3) {
        let _ = chain
            .with_frame(CvlMat::new(frame))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
    }
    assert!(!chain.statistics().is_empty());

    chain.reset();
    assert!(chain.statistics().is_empty());
    assert!(chain.dispersion().is_none());

    let frames = load_resource_frames();
    let mut ok_after_reset = false;
    for frame in frames.iter().take(2) {
        let result = chain
            .with_frame(CvlMat::new(frame.clone()))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        ok_after_reset |= result.get_result().is_ok();
    }
    assert!(ok_after_reset, "reset must keep frames_count = 2");
}

#[test]
fn test_reduce_abs_respects_is_reduced_abs_false() {
    let settings = cvlcore::ProcessingSettings {
        frames_count: 2,
        is_reduced_abs: false,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let frames = load_resource_frames();
    let mut ok = false;
    for frame in frames.into_iter().take(2) {
        let result = chain
            .with_frame(CvlMat::new(frame))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        ok |= result.get_result().is_ok();
    }
    assert!(ok);
}

#[test]
fn test_single_frame_window() {
    let settings = cvlcore::ProcessingSettings {
        frames_count: 1,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let frame = load_resource_frames().remove(0);
    let result = chain
        .with_frame(CvlMat::new(frame))
        .process()
        .grayscale()
        .canny()
        .reduce_abs_recursively()
        .vibration()
        .statistic();
    assert!(result.get_result().is_ok());
}

#[test]
fn test_zero_frame_count_behaves_as_one() {
    let settings = cvlcore::ProcessingSettings {
        frames_count: 0,
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let frame = load_resource_frames().remove(0);
    let result = chain
        .with_frame(CvlMat::new(frame))
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(result.get_result().is_ok());
}
