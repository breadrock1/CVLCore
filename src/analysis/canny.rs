use opencv::core::{bitwise_and_def, Mat, CV_8UC1};
use opencv::imgproc::{
    adaptive_threshold, canny, threshold, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, THRESH_OTSU,
};

use crate::core::{calculate_mat_median, CvlMat};

use super::AnalysisError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CannyThreshold {
    MedianSigma { sigma: f64 },
    Otsu { low_ratio: f64 },
    Adaptive { block_size: i32, c: f64 },
    Manual { low: f64, high: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CannyOptions {
    pub threshold: CannyThreshold,
    pub ksize: i32,
    pub is_l2: bool,
}

impl Default for CannyOptions {
    fn default() -> Self {
        CannyOptions {
            threshold: CannyThreshold::MedianSigma { sigma: 0.05 },
            ksize: 3,
            is_l2: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CannyDiagnostics {
    pub low: f64,
    pub high: f64,
    pub otsu_threshold: Option<f64>,
    pub adaptive_mask_used: bool,
}

pub fn canny_with_threshold(
    gray: &CvlMat,
    dst: &mut CvlMat,
    options: &CannyOptions,
) -> Result<CannyDiagnostics, AnalysisError> {
    validate_input(gray)?;
    validate_ksize(options.ksize)?;

    let mut otsu_value = None;
    let mut adaptive_mask_used = false;

    let (low, high) = match options.threshold {
        CannyThreshold::MedianSigma { sigma } => {
            if !sigma.is_finite() || sigma < 0.0 {
                return Err(AnalysisError::InvalidOptions(
                    "sigma must be finite and >= 0",
                ));
            }

            let median = calculate_mat_median(gray).unwrap_or(0.0);
            (1.0 - sigma + median, 1.0 + sigma + median)
        }
        CannyThreshold::Otsu { low_ratio } => {
            if !low_ratio.is_finite() || !(0.0..=1.0).contains(&low_ratio) {
                return Err(AnalysisError::InvalidOptions(
                    "low_ratio must be finite and in [0, 1]",
                ));
            }

            let threshold = otsu_threshold(gray)?;
            otsu_value = Some(threshold);
            let high = threshold.max(1.0);
            (high * low_ratio, high)
        }
        CannyThreshold::Adaptive { block_size, c } => {
            if block_size < 3 || block_size % 2 == 0 {
                return Err(AnalysisError::InvalidOptions(
                    "block_size must be an odd value >= 3",
                ));
            }
            if !c.is_finite() {
                return Err(AnalysisError::InvalidOptions("c must be finite"));
            }

            let threshold = otsu_threshold(gray)?;
            otsu_value = Some(threshold);
            let high = threshold.max(1.0);
            let low = high * 0.5;

            let mut edges = Mat::default();
            canny(
                gray.frame(),
                &mut edges,
                low,
                high,
                options.ksize,
                options.is_l2,
            )
            .map_err(AnalysisError::Canny)?;

            let mut mask = Mat::default();
            adaptive_threshold(
                gray.frame(),
                &mut mask,
                255.0,
                ADAPTIVE_THRESH_GAUSSIAN_C,
                THRESH_BINARY,
                block_size,
                c,
            )
            .map_err(AnalysisError::Threshold)?;

            bitwise_and_def(&edges, &mask, dst.frame_mut()).map_err(AnalysisError::Mask)?;
            adaptive_mask_used = true;
            (low, high)
        }
        CannyThreshold::Manual { low, high } => {
            if !low.is_finite() || !high.is_finite() || low < 0.0 || high < 0.0 {
                return Err(AnalysisError::InvalidOptions(
                    "manual thresholds must be finite and >= 0",
                ));
            }
            (low, high)
        }
    };

    if !adaptive_mask_used {
        run_canny(gray, dst, low, high, options)?;
    }

    Ok(CannyDiagnostics {
        low,
        high,
        otsu_threshold: otsu_value,
        adaptive_mask_used,
    })
}

fn validate_input(gray: &CvlMat) -> Result<(), AnalysisError> {
    if gray.rows() <= 0 || gray.columns() <= 0 || gray.typ() != CV_8UC1 {
        return Err(AnalysisError::UnsupportedInput(
            "expected a non-empty CV_8UC1 image",
        ));
    }

    Ok(())
}

fn validate_ksize(ksize: i32) -> Result<(), AnalysisError> {
    if !(3..=7).contains(&ksize) || ksize % 2 == 0 {
        return Err(AnalysisError::InvalidOptions(
            "ksize must be an odd value in 3..=7",
        ));
    }

    Ok(())
}

fn otsu_threshold(gray: &CvlMat) -> Result<f64, AnalysisError> {
    threshold(
        gray.frame(),
        &mut Mat::default(),
        0.0,
        255.0,
        THRESH_BINARY | THRESH_OTSU,
    )
    .map_err(AnalysisError::Threshold)
}

fn run_canny(
    gray: &CvlMat,
    dst: &mut CvlMat,
    low: f64,
    high: f64,
    options: &CannyOptions,
) -> Result<(), AnalysisError> {
    canny(
        gray.frame(),
        dst.frame_mut(),
        low,
        high,
        options.ksize,
        options.is_l2,
    )
    .map_err(AnalysisError::Canny)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::CvlMat;
    use opencv::core::{Mat, Rect, Scalar, CV_8UC1, CV_8UC3};
    use opencv::imgproc::{rectangle, LINE_8};
    use rstest::{fixture, rstest};

    fn gray_mat(rows: i32, cols: i32, value: f64) -> CvlMat {
        CvlMat::new(
            Mat::new_rows_cols_with_default(rows, cols, CV_8UC1, Scalar::all(value))
                .expect("failed to create a gray Mat"),
        )
    }

    fn step_mat() -> CvlMat {
        let mut mat = Mat::new_rows_cols_with_default(32, 32, CV_8UC1, Scalar::all(0.0))
            .expect("failed to create a step Mat");
        rectangle(
            &mut mat,
            Rect::new(0, 0, 16, 32),
            Scalar::all(50.0),
            -1,
            LINE_8,
            0,
        )
        .expect("failed to draw the left half of the step");
        rectangle(
            &mut mat,
            Rect::new(16, 0, 16, 32),
            Scalar::all(200.0),
            -1,
            LINE_8,
            0,
        )
        .expect("failed to draw the right half of the step");
        CvlMat::new(mat)
    }

    fn sum_of(mat: &CvlMat) -> f64 {
        opencv::core::sum_elems(mat.frame())
            .expect("failed to sum the Canny output")
            .0
            .iter()
            .sum()
    }

    #[fixture]
    fn step_image() -> CvlMat {
        step_mat()
    }

    #[rstest]
    fn test_default_options_use_median_sigma() {
        let mut dst = CvlMat::default();
        let diag = canny_with_threshold(&gray_mat(8, 8, 100.0), &mut dst, &CannyOptions::default())
            .expect("failed to run Canny with default options");
        assert!((diag.low - 100.95).abs() < 1e-6);
        assert!((diag.high - 101.05).abs() < 1e-6);
        assert_eq!((dst.channels(), dst.dims()), (1, 2));
    }

    #[rstest]
    fn test_otsu_step(step_image: CvlMat) {
        let options = CannyOptions {
            threshold: CannyThreshold::Otsu { low_ratio: 0.5 },
            ..Default::default()
        };
        let mut dst = CvlMat::default();
        let diag = canny_with_threshold(&step_image, &mut dst, &options)
            .expect("failed to run Otsu Canny");
        assert!(diag.otsu_threshold.is_some());
        assert!(diag.low >= 0.0 && diag.low <= diag.high && diag.high <= 255.0);
        assert!(sum_of(&dst) > 0.0);
    }

    #[rstest]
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

    #[rstest]
    fn test_manual_reports_thresholds(step_image: CvlMat) {
        let options = CannyOptions {
            threshold: CannyThreshold::Manual {
                low: 40.0,
                high: 120.0,
            },
            ..Default::default()
        };
        let mut dst = CvlMat::default();
        let diag = canny_with_threshold(&step_image, &mut dst, &options)
            .expect("failed to run manual Canny");
        assert_eq!((diag.low, diag.high), (40.0, 120.0));
    }

    #[rstest]
    #[case(2)]
    #[case(4)]
    fn test_invalid_adaptive_block(step_image: CvlMat, #[case] block_size: i32) {
        let options = CannyOptions {
            threshold: CannyThreshold::Adaptive { block_size, c: 0.0 },
            ..Default::default()
        };
        assert!(matches!(
            canny_with_threshold(&step_image, &mut CvlMat::default(), &options),
            Err(AnalysisError::InvalidOptions(_))
        ));
    }

    #[rstest]
    fn test_ksize_above_seven_is_error(step_image: CvlMat) {
        let options = CannyOptions {
            ksize: 9,
            ..Default::default()
        };
        assert!(matches!(
            canny_with_threshold(&step_image, &mut CvlMat::default(), &options),
            Err(AnalysisError::InvalidOptions(_))
        ));
    }

    #[rstest]
    fn test_empty_input_is_error() {
        assert!(matches!(
            canny_with_threshold(
                &CvlMat::default(),
                &mut CvlMat::default(),
                &CannyOptions::default()
            ),
            Err(AnalysisError::UnsupportedInput(_))
        ));
    }

    #[rstest]
    fn test_non_grayscale_input_is_error() {
        let mat = CvlMat::new(
            Mat::new_rows_cols_with_default(8, 8, CV_8UC3, Scalar::all(0.0))
                .expect("failed to create a color Mat"),
        );
        assert!(matches!(
            canny_with_threshold(&mat, &mut CvlMat::default(), &CannyOptions::default()),
            Err(AnalysisError::UnsupportedInput(_))
        ));
    }

    #[rstest]
    fn test_uniform_otsu_no_panic() {
        let options = CannyOptions {
            threshold: CannyThreshold::Otsu { low_ratio: 0.5 },
            ..Default::default()
        };
        assert!(
            canny_with_threshold(&gray_mat(16, 16, 100.0), &mut CvlMat::default(), &options)
                .is_ok()
        );
    }

    #[rstest]
    #[case(CannyOptions {
        threshold: CannyThreshold::MedianSigma { sigma: -0.1 },
        ..Default::default()
    })]
    #[case(CannyOptions {
        threshold: CannyThreshold::Otsu { low_ratio: 1.5 },
        ..Default::default()
    })]
    #[case(CannyOptions {
        threshold: CannyThreshold::Otsu { low_ratio: f64::NAN },
        ..Default::default()
    })]
    #[case(CannyOptions {
        threshold: CannyThreshold::Adaptive {
            block_size: 5,
            c: f64::NAN,
        },
        ..Default::default()
    })]
    #[case(CannyOptions {
        threshold: CannyThreshold::Manual {
            low: -1.0,
            high: 10.0,
        },
        ..Default::default()
    })]
    fn test_invalid_threshold_parameters_are_errors(
        step_image: CvlMat,
        #[case] options: CannyOptions,
    ) {
        assert!(
            matches!(
                canny_with_threshold(&step_image, &mut CvlMat::default(), &options),
                Err(AnalysisError::InvalidOptions(_))
            ),
            "expected InvalidOptions for {options:?}"
        );
    }
}
