use opencv::core::CV_8UC1;

use crate::analysis::{AnalysisError, AnalysisResult, MotionSettings, FARNEBACK_GAUSSIAN};
use crate::CvlMat;

pub(super) fn validate_input(gray: &CvlMat) -> AnalysisResult<()> {
    if gray.rows() <= 0 || gray.columns() <= 0 || gray.typ() != CV_8UC1 {
        return Err(AnalysisError::UnsupportedInput(
            "expected a non-empty CV_8UC1 image",
        ));
    }

    Ok(())
}

pub(super) fn validate_ksize(ksize: i32) -> AnalysisResult<()> {
    if !(3..=7).contains(&ksize) || ksize % 2 == 0 {
        return Err(AnalysisError::InvalidOptions(
            "ksize must be an odd value in 3..=7",
        ));
    }

    Ok(())
}

pub(super) fn validate_settings(settings: &MotionSettings) -> AnalysisResult<()> {
    let invalid = |message| Err(AnalysisError::InvalidOptions(message));

    if !settings.pyr_scale.is_finite() || settings.pyr_scale <= 0.0 || settings.pyr_scale >= 1.0 {
        return invalid("pyr_scale must be finite and in (0, 1)");
    }
    if settings.levels <= 0 {
        return invalid("levels must be > 0");
    }
    if settings.winsize < 3 || settings.winsize % 2 == 0 {
        return invalid("winsize must be an odd value >= 3");
    }
    if settings.iterations <= 0 {
        return invalid("iterations must be > 0");
    }
    if settings.poly_n <= 0 {
        return invalid("poly_n must be > 0");
    }
    if !settings.poly_sigma.is_finite() || settings.poly_sigma <= 0.0 {
        return invalid("poly_sigma must be finite and > 0");
    }
    if settings.flags != 0 && settings.flags != FARNEBACK_GAUSSIAN {
        return invalid("flags must be 0 or FARNEBACK_GAUSSIAN");
    }
    if !settings.min_magnitude.is_finite() || settings.min_magnitude < 0.0 {
        return invalid("min_magnitude must be finite and >= 0");
    }
    if !settings.scale.is_finite() || settings.scale <= 0.0 {
        return invalid("scale must be finite and > 0");
    }

    Ok(())
}
