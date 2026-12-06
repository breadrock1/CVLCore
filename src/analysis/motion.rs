use opencv::core::{Mat, MatTraitConst, Vec2f};
use opencv::video::calc_optical_flow_farneback;

use crate::analysis::error::AnalysisError;
use crate::analysis::helper::{validate_input, validate_settings};
use crate::analysis::AnalysisResult;
use crate::core::CvlMat;

pub const FARNEBACK_GAUSSIAN: i32 = 256;

const DEFAULT_MOTION_PYR_SCALE: f64 = 0.5;
const DEFAULT_MOTION_LEVELS: i32 = 3;
const DEFAULT_MOTION_WINSIZE: i32 = 15;
const DEFAULT_MOTION_ITERATIONS: i32 = 3;
const DEFAULT_MOTION_POLY_N: i32 = 5;
const DEFAULT_MOTION_POLY_SIGMA: f64 = 1.1;
const DEFAULT_MOTION_FLAGS: i32 = 0;
const DEFAULT_MOTION_MIN_MAGNITUDE: f64 = 0.5;
const DEFAULT_MOTION_SCALE: f64 = 1.0;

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
            pyr_scale: DEFAULT_MOTION_PYR_SCALE,
            levels: DEFAULT_MOTION_LEVELS,
            winsize: DEFAULT_MOTION_WINSIZE,
            iterations: DEFAULT_MOTION_ITERATIONS,
            poly_n: DEFAULT_MOTION_POLY_N,
            poly_sigma: DEFAULT_MOTION_POLY_SIGMA,
            flags: DEFAULT_MOTION_FLAGS,
            min_magnitude: DEFAULT_MOTION_MIN_MAGNITUDE,
            scale: DEFAULT_MOTION_SCALE,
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
    pub fn new(settings: MotionSettings) -> AnalysisResult<Self> {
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

    pub fn set_settings(&mut self, settings: MotionSettings) -> AnalysisResult<()> {
        validate_settings(&settings)?;
        self.settings = settings;
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.prev_gray = None;
        self.flow = Mat::default();
    }

    pub fn update(&mut self, gray: &CvlMat) -> AnalysisResult<Option<Motion>> {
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
    ) -> AnalysisResult<Motion> {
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

    fn store_prev(&mut self, gray: &CvlMat) -> AnalysisResult<()> {
        let prev = self.prev_gray.get_or_insert_with(CvlMat::default);
        gray.frame()
            .copy_to(prev.frame_mut())
            .map_err(AnalysisError::OpticalFlow)
    }
}
