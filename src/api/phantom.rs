use std::marker::PhantomData;

use crate::api::ProcessingSettings;
use crate::native::*;

pub struct ChainStage<Stage> {
    src_frame: CvlMat,
    dst_frame: CvlMat,

    frames: Vec<CvlMat>,
    statistics: Vec<Statistic>,
    dispersion: Option<Dispersion>,

    settings: ProcessingSettings,
    result: Option<ProcessingError>,

    _stage: PhantomData<Stage>
}

impl <Stage> ChainStage<Stage> {
    pub fn get_result(&mut self) -> Result<&CvlMat, &ProcessingError> {
        if let Some(ref err) = self.result {
            return Err(err);
        }

        Ok(&self.dst_frame)
    }

    pub fn set_frames(&mut self, frames: Vec<CvlMat>) {
        self.frames = frames;
    }

    pub fn statistics(&self) -> &Vec<Statistic> {
        self.statistics.as_ref()
    }

    pub fn dispersion(&self) -> Option<&Dispersion> {
        self.dispersion.as_ref()
    }

    fn move_stage_entries<NextStage>(&mut self) -> ChainStage<NextStage> {
        ChainStage {
            src_frame: std::mem::take(&mut self.dst_frame),
            dst_frame: std::mem::take(&mut self.src_frame),
            frames: std::mem::take(&mut self.frames),
            statistics: std::mem::take(&mut self.statistics),
            dispersion: std::mem::take(&mut self.dispersion),
            settings: std::mem::take(&mut self.settings),
            result: std::mem::take(&mut self.result),
            _stage: PhantomData
        }
    }

    fn move_stage_entries_with_error<NextStage>(&mut self, err: ProcessingError) -> ChainStage<NextStage> {
        ChainStage {
            src_frame: std::mem::take(&mut self.dst_frame),
            dst_frame: std::mem::take(&mut self.src_frame),
            frames: std::mem::take(&mut self.frames),
            statistics: std::mem::take(&mut self.statistics),
            dispersion: std::mem::take(&mut self.dispersion),
            settings: std::mem::take(&mut self.settings),
            result: Some(err),
            _stage: PhantomData
        }
    }
}

pub struct Capture;

impl Default for ChainStage<Capture> {
    fn default() -> Self {
        ChainStage {
            src_frame: CvlMat::default(),
            dst_frame: CvlMat::default(),
            frames: Vec::default(),
            statistics: Vec::default(),
            dispersion: None,
            settings: ProcessingSettings::default(),
            result: None,
            _stage: PhantomData,
        }
    }
}

impl ChainStage<Capture> {
    pub fn with_settings(&mut self, settings: ProcessingSettings) -> &mut ChainStage<Capture> {
        self.settings = settings;
        self
    }

    pub fn with_frame(&mut self, frame: CvlMat) -> &mut ChainStage<Capture> {
        self.src_frame = frame;
        self
    }

    pub fn process(&mut self) -> ChainStage<Grayscale> {
        self.move_stage_entries::<Grayscale>()
    }
}

pub struct Grayscale;

impl ChainStage<Grayscale> {
    pub fn grayscale(&mut self) -> ChainStage<Canny> {
        let result = gen_grayscale_frame(&self.src_frame, &mut self.dst_frame);
        if let Err(err) = result {
            self.result = Some(err)
        }

        self.move_stage_entries::<Canny>()
    }
}

pub struct Canny;

impl ChainStage<Canny> {
    pub fn canny(&mut self) -> ChainStage<ReduceABS> {
        if self.result.is_some() {
            return self.move_stage_entries::<ReduceABS>();
        }

        let result = gen_canny_frame_by_sigma(
            &self.src_frame,
            &mut self.dst_frame,
            self.settings.canny_ksize,
            self.settings.canny_sigma,
            self.settings.canny_is_l2,
        );

        if let Err(err) = result {
            return self.move_stage_entries_with_error(err);
        }

        // TODO: Remove cloning frame
        self.frames.push(self.dst_frame.clone());

        self.move_stage_entries::<ReduceABS>()
    }
}

pub struct ReduceABS;

impl ChainStage<ReduceABS> {
    pub fn reduce_abs(mut self) -> ChainStage<Vibration> {
        if self.result.is_some() {
            return self.move_stage_entries::<Vibration>();
        }

        match gen_abs_frame_reduce(&self.frames) {
            Ok(frame) => {
                let mut stage = self.move_stage_entries::<Vibration>();
                stage.dst_frame = frame;
                stage
            },
            Err(err) => {
                self.move_stage_entries_with_error::<Vibration>(err)
            }
        }
    }

    pub fn reduce_abs_recursively(mut self) -> ChainStage<Vibration> {
        if self.result.is_some() {
            return self.move_stage_entries::<Vibration>();
        }

        self.frames.remove(0);

        match gen_abs_frame(&self.frames) {
            Ok(frame) => {
                let mut stage = self.move_stage_entries::<Vibration>();
                stage.dst_frame = frame;
                stage
            },
            Err(err) => {
                self.move_stage_entries_with_error::<Vibration>(err)
            }
        }
    }
}

pub struct Vibration;

impl ChainStage<Vibration> {
    pub fn vibration(mut self) -> ChainStage<ComputeStatistic> {
        if self.result.is_some() {
            return self.move_stage_entries::<ComputeStatistic>();
        }

        let result = compute_vibration(
            &self.src_frame,
            &mut self.dst_frame,
            self.settings.neighbours,
            self.settings.window_size,
            &self.settings.color_bounds,
        );

        if let Err(err) = result {
            return self.move_stage_entries_with_error::<ComputeStatistic>(err);
        }

        self.move_stage_entries::<ComputeStatistic>()
    }
}

pub struct ComputeStatistic;

impl ChainStage<ComputeStatistic> {
    pub fn statistic(mut self) -> ChainStage<Vibration> {
        if self.result.is_some() {
            return self.move_stage_entries::<Vibration>();
        }

        let Some(last_stats) = self.dst_frame.statistic() else {
            let err = ProcessingError::ComputeStatistic;
            return self.move_stage_entries_with_error::<Vibration>(err);
        };

        // TODO: remove cloning
        self.statistics.push(last_stats.clone());

        let old_stats = self.statistics.iter().collect::<Vec<&Statistic>>();
        if old_stats.len() >= self.settings.frames_count {
            let dispersion = compute_statistic(old_stats, self.settings.normalization);
            self.dispersion = Some(dispersion);
        }

        self.move_stage_entries::<Vibration>()
    }
}
