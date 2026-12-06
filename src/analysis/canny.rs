use opencv::core::{bitwise_and_def, Mat};
use opencv::imgproc::{adaptive_threshold, canny, threshold};
use opencv::imgproc::{ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, THRESH_OTSU};

use crate::analysis::error::AnalysisError;
use crate::analysis::helper::{validate_input, validate_ksize};
use crate::analysis::AnalysisResult;
use crate::core::{calculate_mat_median, CvlMat};

const DEFAULT_CANNY_THRESHOLD_KSIZE: i32 = 3;
const DEFAULT_CANNY_THRESHOLD_MEDIAN_SIGMA: f64 = 0.05;
const DEFAULT_CANNY_THRESHOLD_L2_ENABLED: bool = true;

const ADAPTIVE_THRESH: f64 = 255.0;
const OTSU_THRESH: f64 = 0.0;
const OTSU_MAXVAL: f64 = 255.0;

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
            threshold: CannyThreshold::MedianSigma {
                sigma: DEFAULT_CANNY_THRESHOLD_MEDIAN_SIGMA,
            },
            ksize: DEFAULT_CANNY_THRESHOLD_KSIZE,
            is_l2: DEFAULT_CANNY_THRESHOLD_L2_ENABLED,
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
) -> AnalysisResult<CannyDiagnostics> {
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
                ADAPTIVE_THRESH,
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
                    "manual thresholds must be >= 0",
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

fn otsu_threshold(gray: &CvlMat) -> AnalysisResult<f64> {
    threshold(
        gray.frame(),
        &mut Mat::default(),
        OTSU_THRESH,
        OTSU_MAXVAL,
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
) -> AnalysisResult<()> {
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
