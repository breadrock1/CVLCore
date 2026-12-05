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

#[test]
fn test_chain_reuse_many_frames_is_stable() {
    let mut chain = ChainStage::default();
    let frames = load_resource_frames();
    for frame in frames.iter().cycle().take(60) {
        let result = chain
            .with_frame(CvlMat::new(frame.clone()))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        if let Ok(mat) = result.get_result() {
            assert_eq!((mat.channels(), mat.dims()), (4, 2));
        }
    }
    assert_eq!(chain.statistics().len(), 5);
}

fn moving_square_frame(size: i32, offset: i32) -> CvlMat {
    use opencv::core::{Mat, Rect, Scalar, CV_8UC3};
    use opencv::imgproc::{rectangle, LINE_8};

    let mut mat = Mat::new_rows_cols_with_default(size, size, CV_8UC3, Scalar::all(0.0)).unwrap();
    rectangle(
        &mut mat,
        Rect::new(offset, offset, 10, 10),
        Scalar::all(255.0),
        -1,
        LINE_8,
        0,
    )
    .unwrap();
    CvlMat::new(mat)
}

fn two_squares_frame(size: i32, offset: i32) -> CvlMat {
    use opencv::core::{Mat, Rect, Scalar, CV_8UC3};
    use opencv::imgproc::{rectangle, LINE_8};

    let mut mat = Mat::new_rows_cols_with_default(size, size, CV_8UC3, Scalar::all(0.0)).unwrap();
    rectangle(
        &mut mat,
        Rect::new(offset, offset, 10, 10),
        Scalar::all(255.0),
        -1,
        LINE_8,
        0,
    )
    .unwrap();
    rectangle(
        &mut mat,
        Rect::new(size - 10 - offset, offset, 10, 10),
        Scalar::all(255.0),
        -1,
        LINE_8,
        0,
    )
    .unwrap();
    CvlMat::new(mat)
}

fn statistic_sum(statistic: &cvlcore::Statistic) -> u32 {
    statistic.ch1 as u32 + statistic.ch2 as u32 + statistic.ch3 as u32 + statistic.ch4 as u32
}

#[test]
fn test_roi_validation() {
    assert!(cvlcore::Roi::new(0, 0, 10, 10).is_valid_for(32, 32));
    assert!(!cvlcore::Roi::new(30, 30, 10, 10).is_valid_for(32, 32));
    assert!(!cvlcore::Roi::new(0, 0, 0, 10).is_valid_for(32, 32));
    assert!(!cvlcore::Roi::new(-1, 0, 10, 10).is_valid_for(32, 32));
    assert!(!cvlcore::Roi::new(i32::MAX, 0, 1, 1).is_valid_for(32, 32));
    assert!(!cvlcore::Roi::new(0, i32::MAX, 1, 1).is_valid_for(32, 32));
}

#[test]
fn test_invalid_roi_is_error() {
    let settings = cvlcore::ProcessingSettings {
        roi: Some(cvlcore::Roi::new(30, 30, 10, 10)),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let result = chain
        .with_frame(moving_square_frame(32, 0))
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    assert!(matches!(
        result.get_result(),
        Err(cvlcore::ProcessingError::InvalidRoi)
    ));
}

#[test]
fn test_roi_returns_full_frame_with_zeros_outside() {
    let settings = cvlcore::ProcessingSettings {
        roi: Some(cvlcore::Roi::new(0, 0, 16, 16)),
        neighbours: 1,
        window_size: 1,
        color_bounds: cvlcore::ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);

    let mut saw_ok = false;
    for offset in 0..6 {
        let result = chain
            .with_frame(moving_square_frame(32, offset))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        let Ok(mat) = result.get_result() else {
            continue;
        };
        saw_ok = true;
        assert_eq!((mat.rows(), mat.columns()), (32, 32));

        let outside =
            opencv::core::Mat::roi(mat.frame(), opencv::core::Rect::new(16, 0, 16, 32)).unwrap();
        let outside_sum = opencv::core::sum_elems(&outside).unwrap();
        assert_eq!(outside_sum.0.iter().sum::<f64>(), 0.0);

        let inside =
            opencv::core::Mat::roi(mat.frame(), opencv::core::Rect::new(0, 0, 16, 16)).unwrap();
        let inside_sum = opencv::core::sum_elems(&inside).unwrap();
        assert!(inside_sum.0.iter().sum::<f64>() > 0.0);
    }
    assert!(saw_ok);
}

#[test]
fn test_get_result_before_frame_is_no_frame() {
    let chain = ChainStage::default();
    assert!(matches!(
        chain.get_result(),
        Err(cvlcore::ProcessingError::NoFrame)
    ));

    let mut chain = ChainStage::default();
    let frame = CvlMat::new(load_resource_frames().remove(0));
    let _ = chain
        .with_frame(frame)
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();
    chain.reset();
    assert!(matches!(
        chain.get_result(),
        Err(cvlcore::ProcessingError::NoFrame)
    ));
}

#[test]
fn test_downscale_keeps_full_frame_output() {
    use opencv::core::MatTraitConst;

    let settings = cvlcore::ProcessingSettings {
        downscale: Some(0.5),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let frames = load_resource_frames();
    let (rows, cols) = (frames[0].rows(), frames[0].cols());
    let mut saw_ok = false;
    for frame in frames {
        let result = chain
            .with_frame(CvlMat::new(frame))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        if let Ok(mat) = result.get_result() {
            saw_ok = true;
            assert_eq!((mat.rows(), mat.columns()), (rows, cols));
        }
    }
    assert!(saw_ok);
}

#[test]
fn test_invalid_downscale_is_error() {
    for factor in [0.0, -1.0, 1.5] {
        let settings = cvlcore::ProcessingSettings {
            downscale: Some(factor),
            ..Default::default()
        };
        let mut chain = ChainStage::default();
        chain.with_settings(settings);
        let result = chain
            .with_frame(CvlMat::new(load_resource_frames().remove(0)))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        assert!(matches!(
            result.get_result(),
            Err(cvlcore::ProcessingError::InvalidDownscale)
        ));
    }
}

#[test]
fn test_roi_and_downscale_together() {
    let settings = cvlcore::ProcessingSettings {
        roi: Some(cvlcore::Roi::new(0, 0, 16, 16)),
        downscale: Some(0.5),
        neighbours: 1,
        window_size: 1,
        color_bounds: cvlcore::ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);

    let mut saw_ok = false;
    for offset in 0..6 {
        let result = chain
            .with_frame(moving_square_frame(32, offset))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        let Ok(mat) = result.get_result() else {
            continue;
        };
        saw_ok = true;
        assert_eq!((mat.rows(), mat.columns()), (32, 32));

        let outside =
            opencv::core::Mat::roi(mat.frame(), opencv::core::Rect::new(16, 0, 16, 32)).unwrap();
        let outside_sum = opencv::core::sum_elems(&outside).unwrap();
        assert_eq!(outside_sum.0.iter().sum::<f64>(), 0.0);

        let inside =
            opencv::core::Mat::roi(mat.frame(), opencv::core::Rect::new(0, 0, 16, 16)).unwrap();
        let inside_sum = opencv::core::sum_elems(&inside).unwrap();
        assert!(inside_sum.0.iter().sum::<f64>() > 0.0);
    }
    assert!(saw_ok);
}

#[test]
fn test_roi_statistics_cover_only_roi() {
    let full_settings = cvlcore::ProcessingSettings {
        neighbours: 1,
        window_size: 1,
        color_bounds: cvlcore::ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let roi_settings = cvlcore::ProcessingSettings {
        roi: Some(cvlcore::Roi::new(0, 0, 16, 16)),
        ..full_settings
    };

    let mut full_chain = ChainStage::default();
    full_chain.with_settings(full_settings);
    let mut roi_chain = ChainStage::default();
    roi_chain.with_settings(roi_settings);

    for offset in 0..6 {
        let _ = full_chain
            .with_frame(two_squares_frame(32, offset))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        let _ = roi_chain
            .with_frame(two_squares_frame(32, offset))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
    }

    let full_statistic = full_chain.statistics().last().expect("full statistics");
    let roi_statistic = roi_chain.statistics().last().expect("roi statistics");
    assert!(statistic_sum(roi_statistic) > 0);
    assert!(statistic_sum(roi_statistic) < statistic_sum(full_statistic));
}

#[test]
fn test_downscale_scales_statistics() {
    let full_settings = cvlcore::ProcessingSettings {
        neighbours: 1,
        window_size: 1,
        color_bounds: cvlcore::ColorBounds::new(1, 1, 1, 1),
        ..Default::default()
    };
    let downscale_settings = cvlcore::ProcessingSettings {
        downscale: Some(0.5),
        ..full_settings
    };

    let mut full_chain = ChainStage::default();
    full_chain.with_settings(full_settings);
    let mut downscale_chain = ChainStage::default();
    downscale_chain.with_settings(downscale_settings);

    for offset in 0..9 {
        let _ = full_chain
            .with_frame(moving_square_frame(64, offset))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        let _ = downscale_chain
            .with_frame(moving_square_frame(64, offset))
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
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
