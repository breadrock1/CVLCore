use opencv::core::{Mat, Scalar, CV_8UC1, CV_8UC3};

use crate::analysis::test::fixtures::*;
use crate::analysis::{canny_with_threshold, AnalysisError, CannyOptions, CannyThreshold};
use crate::CvlMat;

#[rstest::rstest]
fn test_default_options_use_median_sigma() {
    let mut dst = CvlMat::default();
    let gray = gray_mat(8, 8, 100.0);
    let canny_opts = CannyOptions::default();
    let diag = canny_with_threshold(&gray, &mut dst, &canny_opts)
        .expect("failed to run Canny with default options");

    assert!((diag.low - 100.95).abs() < 1e-6);
    assert!((diag.high - 101.05).abs() < 1e-6);
    assert_eq!((dst.channels(), dst.dims()), (1, 2));
}

#[rstest::rstest]
fn test_otsu_step(step_image: CvlMat) {
    let options = CannyOptions {
        threshold: CannyThreshold::Otsu { low_ratio: 0.5 },
        ..Default::default()
    };

    let mut dst = CvlMat::default();
    let diag =
        canny_with_threshold(&step_image, &mut dst, &options).expect("failed to run Otsu Canny");

    assert!(diag.otsu_threshold.is_some());
    assert!(diag.low >= 0.0 && diag.low <= diag.high && diag.high <= 255.0);
    assert!(sum_of(&dst) > 0.0);
}

#[rstest::rstest]
fn test_adaptive_step_uses_mask(step_image: CvlMat) {
    let options = CannyOptions {
        threshold: CannyThreshold::Adaptive {
            block_size: 5,
            c: 0.0,
        },
        ..Default::default()
    };

    let mut dst = CvlMat::default();
    let diag = canny_with_threshold(&step_image, &mut dst, &options)
        .expect("failed to run adaptive Canny");

    assert!(diag.adaptive_mask_used);
    assert!(diag.otsu_threshold.is_some());
}

#[rstest::rstest]
fn test_manual_reports_thresholds(step_image: CvlMat) {
    let options = CannyOptions {
        threshold: CannyThreshold::Manual {
            low: 40.0,
            high: 120.0,
        },
        ..Default::default()
    };

    let mut dst = CvlMat::default();
    let diag =
        canny_with_threshold(&step_image, &mut dst, &options).expect("failed to run manual Canny");

    assert_eq!((diag.low, diag.high), (40.0, 120.0));
}

#[rstest::rstest]
#[case(2)]
#[case(4)]
fn test_invalid_adaptive_block(step_image: CvlMat, #[case] block_size: i32) {
    let options = CannyOptions {
        threshold: CannyThreshold::Adaptive { block_size, c: 0.0 },
        ..Default::default()
    };

    let mut dst = CvlMat::default();
    let diag = canny_with_threshold(&step_image, &mut dst, &options);

    assert!(matches!(diag, Err(AnalysisError::InvalidOptions(_))));
}

#[rstest::rstest]
fn test_ksize_above_seven_is_error(step_image: CvlMat) {
    let options = CannyOptions {
        ksize: 9,
        ..Default::default()
    };
    let mut dst = CvlMat::default();
    let diag = canny_with_threshold(&step_image, &mut dst, &options);

    assert!(matches!(diag, Err(AnalysisError::InvalidOptions(_))));
}

#[rstest::rstest]
fn test_empty_input_is_error() {
    let diag = canny_with_threshold(
        &CvlMat::default(),
        &mut CvlMat::default(),
        &CannyOptions::default(),
    );

    assert!(matches!(diag, Err(AnalysisError::UnsupportedInput(_))));
}

#[rstest::rstest]
fn test_non_grayscale_input_is_error() {
    let mat = Mat::new_rows_cols_with_default(8, 8, CV_8UC3, Scalar::all(0.0))
        .expect("failed to create a color Mat");

    let mat = CvlMat::new(mat);
    let mut dst = CvlMat::default();
    let diag = canny_with_threshold(&mat, &mut dst, &CannyOptions::default());
    assert!(matches!(diag, Err(AnalysisError::UnsupportedInput(_))));
}

#[rstest::rstest]
fn test_uniform_otsu_no_panic() {
    let options = CannyOptions {
        threshold: CannyThreshold::Otsu { low_ratio: 0.5 },
        ..Default::default()
    };

    let mut dst = CvlMat::default();
    let gray = gray_mat(16, 16, 100.0);
    let diag = canny_with_threshold(&gray, &mut dst, &options);
    assert!(diag.is_ok());
}

#[rstest::rstest]
#[case(canny_median_sigma())]
#[case(canny_otsu())]
#[case(canny_otsu_low_ratio_nan())]
#[case(canny_adaptive())]
#[case(canny_manual())]
fn test_invalid_threshold_parameters_are_errors(step_image: CvlMat, #[case] options: CannyOptions) {
    let mut dst = CvlMat::default();
    let diag = canny_with_threshold(&step_image, &mut dst, &options);

    assert!(
        matches!(diag, Err(AnalysisError::InvalidOptions(_))),
        "expected InvalidOptions for {options:?}"
    );
}

#[inline]
fn gray_mat(rows: i32, cols: i32, value: f64) -> CvlMat {
    let mat = Mat::new_rows_cols_with_default(rows, cols, CV_8UC1, Scalar::all(value))
        .expect("failed to create a gray Mat");

    CvlMat::new(mat)
}

#[inline]
fn sum_of(mat: &CvlMat) -> f64 {
    opencv::core::sum_elems(mat.frame())
        .expect("failed to sum the Canny output")
        .0
        .iter()
        .sum()
}
