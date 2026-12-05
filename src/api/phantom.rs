use std::marker::PhantomData;

use crate::api::ProcessingSettings;
use crate::core::*;

#[derive(Default)]
struct ProcessingState {
    current: CvlMat,
    buffer: CvlMat,
    frames: Vec<CvlMat>,
    statistics: Vec<Statistic>,
    dispersion: Option<Dispersion>,
    settings: ProcessingSettings,
    error: Option<ProcessingError>,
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
        self.current = CvlMat::default();
        self.buffer = CvlMat::default();
        self.reset_history();
        self.error = None;
    }

    fn result(&self) -> Result<&CvlMat, &ProcessingError> {
        match self.error.as_ref() {
            Some(err) => Err(err),
            None => Ok(&self.current),
        }
    }

    fn apply<F>(&mut self, operation: F)
    where
        F: FnOnce(&CvlMat, &mut CvlMat) -> ProcessingResult,
    {
        if self.error.is_some() {
            return;
        }

        if let Err(err) = operation(&self.current, &mut self.buffer) {
            self.error = Some(err);
            return;
        }

        std::mem::swap(&mut self.current, &mut self.buffer);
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
            gen_abs_frame_reduce(&self.frames)
        };

        match result {
            Ok(frame) => self.current = frame,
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
            let stats = self.statistics.iter().collect::<Vec<&Statistic>>();
            self.dispersion = Some(compute_statistic(stats, self.settings.normalization));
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
pub struct Grayscale;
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
        stage.state.settings = settings;
        stage
    }

    pub fn with_settings(&mut self, settings: ProcessingSettings) -> &mut Self {
        self.state.settings = settings;
        self.state.reset_all();
        self
    }

    pub fn reset(&mut self) {
        self.state.reset_all();
    }

    pub fn with_frame(&mut self, frame: CvlMat) -> &mut Self {
        self.state.current = frame;
        self.state.buffer = CvlMat::default();
        self.state.error = None;
        self.state.dispersion = None;
        self
    }

    pub fn process(&mut self) -> Stage<'_, Grayscale> {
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
}

impl<'a> Stage<'a, Grayscale> {
    pub fn grayscale(self) -> Stage<'a, Canny> {
        self.state.apply(gen_grayscale_frame);
        self.next()
    }
}

impl<'a> Stage<'a, Canny> {
    pub fn canny(self) -> Stage<'a, ReduceABS> {
        let (ksize, sigma, is_l2) = (
            self.state.settings.canny_ksize,
            self.state.settings.canny_sigma,
            self.state.settings.canny_is_l2,
        );

        self.state
            .apply(|src, dst| gen_canny_frame_by_sigma(src, dst, ksize, sigma, is_l2));

        if self.state.error.is_none() {
            let dimensions_changed = self.state.frames.last().is_some_and(|last| {
                last.rows() != self.state.current.rows()
                    || last.columns() != self.state.current.columns()
                    || last.channels() != self.state.current.channels()
                    || last.typ() != self.state.current.typ()
            });
            if dimensions_changed {
                self.state.reset_history();
            }

            let frame = self.state.current.clone();
            self.state.frames.push(frame);

            let window = self.state.window();
            if self.state.frames.len() > window {
                self.state.frames.remove(0);
            }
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
        let (neighbours, window_size, color_bounds) = (
            self.state.settings.neighbours,
            self.state.settings.window_size,
            self.state.settings.color_bounds,
        );

        self.state
            .apply(|src, dst| compute_vibration(src, dst, neighbours, window_size, &color_bounds));

        self.next()
    }
}

impl<'a> Stage<'a, ComputeStatistic> {
    pub fn statistic(self) -> Stage<'a, Processed> {
        self.state.statistic();
        self.next()
    }
}
