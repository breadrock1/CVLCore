use std::marker::PhantomData;

use opencv::core::{Mat, MatTrait, MatTraitConst, Point, Rect, Vector, CV_64FC4, CV_8UC1};
use opencv::imgproc::{INTER_AREA, INTER_NEAREST};

use crate::analysis::{Motion, MotionAnalyzer, MotionSettings};
use crate::api::{ProcessingSettings, Roi};
use crate::core::*;
use crate::core::{
    compute_vibration_with_points, gen_abs_frame_reduce_with_pool, gen_grayscale_frame_mat, MatPool,
};

struct ProcessingState {
    current: CvlMat,
    frames: Vec<CvlMat>,
    statistics: Vec<Statistic>,
    dispersion: Option<Dispersion>,
    settings: ProcessingSettings,
    error: Option<ProcessingError>,
    pool: MatPool,
    points: Vector<Point>,
    frame_size: (i32, i32),
    has_frame: bool,
    motion_analyzer: Option<MotionAnalyzer>,
    motion_settings: MotionSettings,
    motion: Option<Motion>,
}

impl Default for ProcessingState {
    fn default() -> Self {
        let settings = ProcessingSettings::default();
        let window = settings.frames_count.max(1);

        ProcessingState {
            current: CvlMat::default(),
            frames: Vec::with_capacity(window),
            statistics: Vec::with_capacity(window),
            dispersion: None,
            settings,
            error: None,
            pool: MatPool::new(window + 8),
            points: Vector::new(),
            frame_size: (0, 0),
            has_frame: false,
            motion_analyzer: None,
            motion_settings: MotionSettings::default(),
            motion: None,
        }
    }
}

impl ProcessingState {
    fn window(&self) -> usize {
        self.settings.frames_count.max(1)
    }

    fn reset_history(&mut self) {
        self.frames.clear();
        self.statistics.clear();
        self.dispersion = None;
    }

    fn reset_all(&mut self) {
        let old = std::mem::take(&mut self.current);
        self.pool.recycle(old);
        self.reset_history();
        self.error = None;
        self.frame_size = (0, 0);
        self.has_frame = false;
        self.motion_analyzer = None;
        self.motion = None;
    }

    fn validate_roi(&mut self) {
        if self.error.is_some() {
            return;
        }

        if let Some(roi) = self.settings.roi {
            if !roi.is_valid_for(self.frame_size.0, self.frame_size.1) {
                self.error = Some(ProcessingError::InvalidRoi);
            }
        }
    }

    fn downscale_if_needed(&mut self) {
        if self.error.is_some() {
            return;
        }

        let Some(scale) = self.settings.downscale else {
            return;
        };

        if !(scale > 0.0 && scale <= 1.0) {
            self.error = Some(ProcessingError::InvalidDownscale);
            return;
        }

        let rows = self.current.rows();
        let cols = self.current.columns();
        if rows <= 0 || cols <= 0 {
            self.error = Some(ProcessingError::InvalidDownscale);
            return;
        }

        let target_rows = ((rows as f64 * scale).round() as i32).max(1);
        let target_cols = ((cols as f64 * scale).round() as i32).max(1);
        let mut dst = self.pool.acquire(target_rows, target_cols, CV_8UC1);

        match gen_resized_frame(
            &self.current,
            &mut dst,
            target_rows,
            target_cols,
            INTER_AREA,
        ) {
            Ok(()) => {
                let old = std::mem::replace(&mut self.current, dst);
                self.pool.recycle(old);
            }
            Err(err) => {
                self.pool.recycle(dst);
                self.error = Some(err);
            }
        }
    }

    fn upscale_if_needed(&mut self, mut output: CvlMat) -> CvlMat {
        if self.error.is_some() {
            return output;
        }

        let Some(scale) = self.settings.downscale else {
            return output;
        };

        if !(scale > 0.0 && scale <= 1.0) {
            return output;
        }

        let (target_rows, target_cols) = match self.settings.roi {
            Some(roi) => (roi.height, roi.width),
            None => self.frame_size,
        };
        if target_rows <= 0 || target_cols <= 0 {
            return output;
        }

        let mut dst = self.pool.acquire(target_rows, target_cols, CV_64FC4);
        match gen_resized_frame(&output, &mut dst, target_rows, target_cols, INTER_NEAREST) {
            Ok(()) => {
                let statistic = output.take_statistic().unwrap_or_default();
                dst.set_statistic(statistic);
                self.pool.recycle(output);
                dst
            }
            Err(err) => {
                self.pool.recycle(dst);
                self.pool.recycle(output);
                self.error = Some(err);
                CvlMat::default()
            }
        }
    }

    fn finalize_output(&mut self, mut output: CvlMat) {
        let Some(roi) = self.settings.roi else {
            let old = std::mem::replace(&mut self.current, output);
            self.pool.recycle(old);
            return;
        };

        let (frame_rows, frame_cols) = self.frame_size;
        let rect = Rect::new(roi.x, roi.y, roi.width, roi.height);
        let mut canvas = self.pool.acquire(frame_rows, frame_cols, CV_64FC4);

        let result = (|| -> Result<(), ProcessingError> {
            canvas
                .frame_mut()
                .fit(frame_rows, frame_cols, CV_64FC4)
                .map_err(ProcessingError::RoiOperation)?;
            canvas
                .frame_mut()
                .set_zero()
                .map_err(ProcessingError::RoiOperation)?;

            {
                let mut roi_dst = Mat::roi_mut(canvas.frame_mut(), rect)
                    .map_err(ProcessingError::RoiOperation)?;
                output
                    .frame()
                    .copy_to(&mut roi_dst)
                    .map_err(ProcessingError::RoiOperation)?;
            }

            Ok(())
        })();

        if let Err(err) = result {
            self.pool.recycle(canvas);
            self.pool.recycle(output);
            self.error = Some(err);
            return;
        }

        canvas.set_statistic(output.take_statistic().unwrap_or_default());
        let old = std::mem::replace(&mut self.current, canvas);
        self.pool.recycle(old);
        self.pool.recycle(output);
    }

    fn result(&self) -> Result<&CvlMat, &ProcessingError> {
        static NO_FRAME: ProcessingError = ProcessingError::NoFrame;

        if !self.has_frame {
            return Err(&NO_FRAME);
        }

        match self.error.as_ref() {
            Some(err) => Err(err),
            None => Ok(&self.current),
        }
    }

    fn apply_into<F>(&mut self, rows: i32, cols: i32, typ: i32, operation: F)
    where
        F: FnOnce(&CvlMat, &mut CvlMat) -> ProcessingResult,
    {
        if self.error.is_some() {
            return;
        }

        let mut dst = self.pool.acquire(rows, cols, typ);
        match operation(&self.current, &mut dst) {
            Ok(()) => {
                let old = std::mem::replace(&mut self.current, dst);
                self.pool.recycle(old);
            }
            Err(err) => {
                self.pool.recycle(dst);
                self.error = Some(err);
            }
        }
    }

    fn grayscale(&mut self) {
        if self.error.is_some() {
            return;
        }

        if let Some(roi) = self.settings.roi {
            let rect = Rect::new(roi.x, roi.y, roi.width, roi.height);
            let mut dst = self.pool.acquire(roi.height, roi.width, CV_8UC1);

            let result = match Mat::roi(self.current.frame(), rect) {
                Ok(roi_view) => gen_grayscale_frame_mat(&roi_view, &mut dst),
                Err(err) => Err(ProcessingError::RoiOperation(err)),
            };

            match result {
                Ok(()) => {
                    let old = std::mem::replace(&mut self.current, dst);
                    self.pool.recycle(old);
                }
                Err(err) => {
                    self.pool.recycle(dst);
                    self.error = Some(err);
                }
            }
        } else {
            let rows = self.current.rows();
            let cols = self.current.columns();
            self.apply_into(rows, cols, CV_8UC1, gen_grayscale_frame);
        }
    }

    fn canny(&mut self) {
        if self.error.is_some() {
            return;
        }

        let rows = self.current.rows();
        let cols = self.current.columns();
        let (ksize, sigma, is_l2) = (
            self.settings.canny_ksize,
            self.settings.canny_sigma,
            self.settings.canny_is_l2,
        );

        self.apply_into(rows, cols, CV_8UC1, |src, dst| {
            gen_canny_frame_by_sigma(src, dst, ksize, sigma, is_l2)
        });

        if self.error.is_none() {
            let dimensions_changed = self.frames.last().is_some_and(|last| {
                last.rows() != self.current.rows()
                    || last.columns() != self.current.columns()
                    || last.channels() != self.current.channels()
                    || last.typ() != self.current.typ()
            });
            if dimensions_changed {
                self.reset_history();
            }

            let frame = std::mem::take(&mut self.current);
            self.frames.push(frame);

            let window = self.window();
            if self.frames.len() > window {
                let evicted = self.frames.remove(0);
                self.pool.recycle(evicted);
            }
        }
    }

    fn optical_flow(&mut self) {
        if self.error.is_some() {
            return;
        }

        if self.motion_analyzer.is_none() || self.motion_settings != self.settings.motion {
            match MotionAnalyzer::new(self.settings.motion) {
                Ok(analyzer) => {
                    self.motion_analyzer = Some(analyzer);
                    self.motion_settings = self.settings.motion;
                    self.motion = None;
                }
                Err(err) => {
                    self.error = Some(ProcessingError::OpticalFlow(err));
                    return;
                }
            }
        }

        let Some(analyzer) = self.motion_analyzer.as_mut() else {
            self.error = Some(ProcessingError::OpticalFlow(
                crate::analysis::AnalysisError::UnsupportedInput(
                    "motion analyzer is not initialized",
                ),
            ));
            return;
        };

        match analyzer.update(&self.current) {
            Ok(motion) => self.motion = motion,
            Err(err) => {
                self.motion = None;
                self.error = Some(ProcessingError::OpticalFlow(err));
            }
        }
    }

    fn reduce(&mut self, recursive_only: bool) {
        if self.error.is_some() {
            return;
        }

        if self.frames.len() < self.window() {
            self.error = Some(ProcessingError::NotEnoughFrames);
            return;
        }

        let use_recursive = recursive_only || !self.settings.is_reduced_abs;
        let result = if use_recursive {
            gen_abs_frame(&self.frames)
        } else {
            gen_abs_frame_reduce_with_pool(&self.frames, &mut self.pool)
        };

        match result {
            Ok(frame) => {
                let old = std::mem::replace(&mut self.current, frame);
                self.pool.recycle(old);
            }
            Err(err) => {
                self.error = Some(err);
                self.reset_history();
            }
        }
    }

    fn statistic(&mut self) {
        if self.error.is_some() {
            return;
        }

        let Some(statistic) = self.current.statistic().cloned() else {
            self.error = Some(ProcessingError::ComputeStatistic);
            return;
        };

        let window = self.window();
        self.statistics.push(statistic);
        if self.statistics.len() > window {
            self.statistics.remove(0);
        }

        if self.statistics.len() >= window {
            let dispersion = compute_statistic(&self.statistics, self.settings.normalization);
            self.dispersion = Some(dispersion);
        }
    }
}

/// Owner of the processing state. Create it once and reuse it for every frame.
pub struct ChainStage<S> {
    state: ProcessingState,
    _stage: PhantomData<S>,
}

/// Borrowing view of [`ChainStage`] for one stage of the pipeline.
pub struct Stage<'a, S> {
    state: &'a mut ProcessingState,
    _stage: PhantomData<S>,
}

pub struct Capture;
pub struct RoiStage;
pub struct Grayscale;
pub struct Downscale;
pub struct OpticalFlow;
pub struct Canny;
pub struct ReduceABS;
pub struct Vibration;
pub struct ComputeStatistic;
pub struct Processed;

impl Default for ChainStage<Capture> {
    fn default() -> Self {
        ChainStage {
            state: ProcessingState::default(),
            _stage: PhantomData,
        }
    }
}

impl ChainStage<Capture> {
    pub fn new(settings: ProcessingSettings) -> Self {
        let mut stage = ChainStage::default();
        stage.with_settings(settings);
        stage
    }

    pub fn with_settings(&mut self, settings: ProcessingSettings) -> &mut Self {
        self.state.settings = settings;
        let window = self.state.window();
        self.state.pool.set_capacity(window + 8);
        self.state.reset_all();
        self.state.frames.reserve(window);
        self.state.statistics.reserve(window);
        self
    }

    pub fn reset(&mut self) {
        self.state.reset_all();
    }

    pub fn with_frame(&mut self, frame: CvlMat) -> &mut Self {
        let frame_size = (frame.rows(), frame.columns());
        let old = std::mem::replace(&mut self.state.current, frame);
        self.state.pool.recycle(old);
        self.state.frame_size = frame_size;
        self.state.has_frame = true;
        self.state.error = None;
        self.state.dispersion = None;
        self.state.motion = None;
        self
    }

    pub fn process(&mut self) -> Stage<'_, Grayscale> {
        self.state.validate_roi();
        Stage {
            state: &mut self.state,
            _stage: PhantomData,
        }
    }

    pub fn get_result(&self) -> Result<&CvlMat, &ProcessingError> {
        self.state.result()
    }

    pub fn statistics(&self) -> &[Statistic] {
        &self.state.statistics
    }

    pub fn dispersion(&self) -> Option<&Dispersion> {
        self.state.dispersion.as_ref()
    }

    /// Optical-flow result of the current frame, if `optical_flow()` was called.
    pub fn motion(&self) -> Option<&Motion> {
        self.state.motion.as_ref()
    }
}

impl<'a, S> Stage<'a, S> {
    fn next<N>(self) -> Stage<'a, N> {
        Stage {
            state: self.state,
            _stage: PhantomData,
        }
    }

    pub fn get_result(&self) -> Result<&CvlMat, &ProcessingError> {
        self.state.result()
    }

    pub fn statistics(&self) -> &[Statistic] {
        &self.state.statistics
    }

    pub fn dispersion(&self) -> Option<&Dispersion> {
        self.state.dispersion.as_ref()
    }

    /// Optical-flow result of the current frame, if `optical_flow()` was called.
    pub fn motion(&self) -> Option<&Motion> {
        self.state.motion.as_ref()
    }
}

impl<'a> Stage<'a, Grayscale> {
    /// Crops the current frame to `roi` before grayscale conversion.
    pub fn roi(self, roi: Roi) -> Stage<'a, RoiStage> {
        if self.state.error.is_none() {
            self.state.settings.roi = Some(roi);
            if !roi.is_valid_for(self.state.frame_size.0, self.state.frame_size.1) {
                self.state.error = Some(ProcessingError::InvalidRoi);
            }
        }
        self.next()
    }

    pub fn grayscale(self) -> Stage<'a, Canny> {
        self.state.grayscale();
        self.next()
    }
}

impl<'a> Stage<'a, RoiStage> {
    pub fn grayscale(self) -> Stage<'a, Canny> {
        self.state.grayscale();
        self.next()
    }
}

impl<'a> Stage<'a, Canny> {
    pub fn canny(self) -> Stage<'a, ReduceABS> {
        self.state.downscale_if_needed();
        self.state.canny();
        self.next()
    }

    /// Applies downscaling now, before Canny.
    pub fn downscale(self, factor: f64) -> Stage<'a, Downscale> {
        if self.state.error.is_none() {
            self.state.settings.downscale = Some(factor);
            self.state.downscale_if_needed();
        }
        self.next()
    }

    /// Runs Farneback optical flow on the current grayscale frame.
    pub fn optical_flow(self) -> Stage<'a, OpticalFlow> {
        self.state.optical_flow();
        self.next()
    }
}

impl<'a> Stage<'a, Downscale> {
    pub fn canny(self) -> Stage<'a, ReduceABS> {
        self.state.canny();
        self.next()
    }

    pub fn optical_flow(self) -> Stage<'a, OpticalFlow> {
        self.state.optical_flow();
        self.next()
    }
}

impl<'a> Stage<'a, OpticalFlow> {
    pub fn canny(self) -> Stage<'a, ReduceABS> {
        self.state.canny();
        self.next()
    }

    pub fn downscale(self, factor: f64) -> Stage<'a, Downscale> {
        if self.state.error.is_none() {
            self.state.settings.downscale = Some(factor);
            self.state.downscale_if_needed();
        }
        self.next()
    }
}

impl<'a> Stage<'a, ReduceABS> {
    pub fn reduce_abs(self) -> Stage<'a, Vibration> {
        self.state.reduce(false);
        self.next()
    }

    pub fn reduce_abs_recursively(self) -> Stage<'a, Vibration> {
        self.state.reduce(true);
        self.next()
    }
}

impl<'a> Stage<'a, Vibration> {
    pub fn vibration(self) -> Stage<'a, ComputeStatistic> {
        if self.state.error.is_none() {
            let rows = self.state.current.rows();
            let cols = self.state.current.columns();
            let mut dst = self.state.pool.acquire(rows, cols, CV_64FC4);
            let (neighbours, window_size, color_bounds) = (
                self.state.settings.neighbours,
                self.state.settings.window_size,
                self.state.settings.color_bounds,
            );

            self.state.points.clear();
            let result = compute_vibration_with_points(
                &self.state.current,
                &mut dst,
                neighbours,
                window_size,
                &color_bounds,
                &mut self.state.points,
            );

            match result {
                Ok(()) => {
                    let upscaled = self.state.upscale_if_needed(dst);
                    if self.state.error.is_none() {
                        self.state.finalize_output(upscaled);
                    }
                }
                Err(err) => {
                    self.state.pool.recycle(dst);
                    self.state.error = Some(err);
                }
            }
        }

        self.next()
    }
}

impl<'a> Stage<'a, ComputeStatistic> {
    pub fn statistic(self) -> Stage<'a, Processed> {
        self.state.statistic();
        self.next()
    }
}
