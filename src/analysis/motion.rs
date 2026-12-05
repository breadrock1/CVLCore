use opencv::core::{Mat, MatTraitConst, Vec2f, CV_8UC1};
use opencv::video::calc_optical_flow_farneback;

use crate::core::CvlMat;

use super::AnalysisError;

pub const FARNEBACK_GAUSSIAN: i32 = 256;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionSettings {
    pub pyr_scale: f64,
    pub levels: i32,
    pub winsize: i32,
    pub iterations: i32,
    pub poly_n: i32,
    pub poly_sigma: f64,
    pub flags: i32,
    pub min_magnitude: f64,
    pub scale: f64,
}

impl Default for MotionSettings {
    fn default() -> Self {
        MotionSettings {
            pyr_scale: 0.5,
            levels: 3,
            winsize: 15,
            iterations: 3,
            poly_n: 5,
            poly_sigma: 1.1,
            flags: 0,
            min_magnitude: 0.5,
            scale: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    pub mean_dx: f64,
    pub mean_dy: f64,
    pub speed_px_per_frame: f64,
    pub angle_rad: f64,
    pub valid_ratio: f64,
    pub samples: usize,
}

pub struct MotionAnalyzer {
    settings: MotionSettings,
    prev_gray: Option<CvlMat>,
    flow: Mat,
}

impl MotionAnalyzer {
    pub fn new(settings: MotionSettings) -> Result<Self, AnalysisError> {
        validate_settings(&settings)?;
        Ok(MotionAnalyzer {
            settings,
            prev_gray: None,
            flow: Mat::default(),
        })
    }

    pub fn settings(&self) -> &MotionSettings {
        &self.settings
    }

    pub fn set_settings(&mut self, settings: MotionSettings) -> Result<(), AnalysisError> {
        validate_settings(&settings)?;
        self.settings = settings;
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.prev_gray = None;
        self.flow = Mat::default();
    }

    pub fn update(&mut self, gray: &CvlMat) -> Result<Option<Motion>, AnalysisError> {
        validate_input(gray)?;

        let geometry_changed = self.prev_gray.as_ref().is_some_and(|prev| {
            prev.rows() != gray.rows()
                || prev.columns() != gray.columns()
                || prev.typ() != gray.typ()
        });

        if self.prev_gray.is_none() || geometry_changed {
            self.store_prev(gray)?;
            return Ok(None);
        }

        let Some(prev) = self.prev_gray.as_ref() else {
            self.store_prev(gray)?;
            return Ok(None);
        };

        match Self::compute(prev, gray, &mut self.flow, &self.settings) {
            Ok(motion) => {
                self.store_prev(gray)?;
                Ok(Some(motion))
            }
            Err(err) => {
                self.prev_gray = None;
                Err(err)
            }
        }
    }

    fn compute(
        prev: &CvlMat,
        gray: &CvlMat,
        flow: &mut Mat,
        settings: &MotionSettings,
    ) -> Result<Motion, AnalysisError> {
        calc_optical_flow_farneback(
            prev.frame(),
            gray.frame(),
            flow,
            settings.pyr_scale,
            settings.levels,
            settings.winsize,
            settings.iterations,
            settings.poly_n,
            settings.poly_sigma,
            settings.flags,
        )
        .map_err(AnalysisError::OpticalFlow)?;

        let rows = gray.rows();
        let cols = gray.columns();
        let total = (rows as usize) * (cols as usize);
        let mut sum_dx = 0.0f64;
        let mut sum_dy = 0.0f64;
        let mut sum_magnitude = 0.0f64;
        let mut samples = 0usize;

        for row in 0..rows {
            for col in 0..cols {
                let vector = flow
                    .at_2d::<Vec2f>(row, col)
                    .map_err(AnalysisError::OpticalFlow)?;
                let dx = vector.0[0] as f64;
                let dy = vector.0[1] as f64;
                let magnitude = dx.hypot(dy);

                if !dx.is_finite()
                    || !dy.is_finite()
                    || !magnitude.is_finite()
                    || magnitude < settings.min_magnitude
                {
                    continue;
                }

                sum_dx += dx;
                sum_dy += dy;
                sum_magnitude += magnitude;
                samples += 1;
            }
        }

        if samples == 0 {
            return Ok(Motion::default());
        }

        let count = samples as f64;
        let mean_dx = settings.scale * sum_dx / count;
        let mean_dy = settings.scale * sum_dy / count;

        Ok(Motion {
            mean_dx,
            mean_dy,
            speed_px_per_frame: settings.scale * sum_magnitude / count,
            angle_rad: mean_dy.atan2(mean_dx),
            valid_ratio: samples as f64 / total as f64,
            samples,
        })
    }

    fn store_prev(&mut self, gray: &CvlMat) -> Result<(), AnalysisError> {
        let prev = self.prev_gray.get_or_insert_with(CvlMat::default);
        gray.frame()
            .copy_to(prev.frame_mut())
            .map_err(AnalysisError::OpticalFlow)
    }
}

fn validate_input(gray: &CvlMat) -> Result<(), AnalysisError> {
    if gray.rows() <= 0 || gray.columns() <= 0 || gray.typ() != CV_8UC1 {
        return Err(AnalysisError::UnsupportedInput(
            "expected a non-empty CV_8UC1 image",
        ));
    }

    Ok(())
}

fn validate_settings(settings: &MotionSettings) -> Result<(), AnalysisError> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::CvlMat;
    use opencv::core::{Mat, MatTraitConst, Rect, Scalar, CV_8UC1, CV_8UC3};
    use opencv::imgproc::{rectangle, LINE_8};
    use rstest::rstest;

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

    #[rstest]
    fn test_first_frame_returns_none() {
        let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
            .expect("failed to create the motion analyzer");
        assert!(analyzer
            .update(&checkerboard(64, 8))
            .expect("failed to update the analyzer")
            .is_none());
    }

    #[rstest]
    fn test_translation_detected() {
        let settings = MotionSettings {
            min_magnitude: 0.5,
            ..Default::default()
        };
        let mut analyzer =
            MotionAnalyzer::new(settings).expect("failed to create the motion analyzer");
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

    #[rstest]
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

    #[rstest]
    fn test_scale_multiplies_translation() {
        let settings = MotionSettings {
            scale: 2.0,
            ..Default::default()
        };
        let mut analyzer =
            MotionAnalyzer::new(settings).expect("failed to create the motion analyzer");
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

    #[rstest]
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

    #[rstest]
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

    #[rstest]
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

    #[rstest]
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

    #[rstest]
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

    #[rstest]
    fn test_default_settings_values() {
        let settings = MotionSettings::default();
        assert_eq!(
            (settings.pyr_scale, settings.levels, settings.winsize),
            (0.5, 3, 15)
        );
        assert_eq!((settings.min_magnitude, settings.scale), (0.5, 1.0));
    }
}
