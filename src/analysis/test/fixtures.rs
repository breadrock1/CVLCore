use opencv::core::{Mat, Rect, Scalar, CV_8UC1};
use opencv::imgproc::{rectangle, LINE_8};
use rstest::fixture;

use crate::analysis::{CannyOptions, CannyThreshold};
use crate::CvlMat;

#[fixture]
pub fn step_image() -> CvlMat {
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

#[fixture]
pub fn canny_median_sigma() -> CannyOptions {
    CannyOptions {
        threshold: CannyThreshold::MedianSigma { sigma: -0.1 },
        ..Default::default()
    }
}

#[fixture]
pub fn canny_otsu() -> CannyOptions {
    CannyOptions {
        threshold: CannyThreshold::Otsu { low_ratio: 1.5 },
        ..Default::default()
    }
}

#[fixture]
pub fn canny_otsu_low_ratio_nan() -> CannyOptions {
    CannyOptions {
        threshold: CannyThreshold::Otsu {
            low_ratio: f64::NAN,
        },
        ..Default::default()
    }
}

#[fixture]
pub fn canny_adaptive() -> CannyOptions {
    CannyOptions {
        threshold: CannyThreshold::Adaptive {
            block_size: 5,
            c: f64::NAN,
        },
        ..Default::default()
    }
}

#[fixture]
pub fn canny_manual() -> CannyOptions {
    CannyOptions {
        threshold: CannyThreshold::Manual {
            low: -1.0,
            high: 10.0,
        },
        ..Default::default()
    }
}
