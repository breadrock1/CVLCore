use crate::analysis::MotionSettings;
use crate::core::ColorBounds;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Roi {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Roi {
    pub fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Roi {
            x,
            y,
            width,
            height,
        }
    }

    pub fn is_valid_for(&self, rows: i32, cols: i32) -> bool {
        if self.width <= 0 || self.height <= 0 || self.x < 0 || self.y < 0 {
            return false;
        }

        let Some(right) = self.x.checked_add(self.width) else {
            return false;
        };
        let Some(bottom) = self.y.checked_add(self.height) else {
            return false;
        };

        right <= cols && bottom <= rows
    }
}

pub struct ProcessingSettings {
    pub frames_count: usize,
    pub neighbours: i32,
    pub window_size: i32,
    pub is_reduced_abs: bool,
    pub canny_ksize: i32,
    pub canny_sigma: f64,
    pub canny_is_l2: bool,
    pub normalization: f32,
    pub color_bounds: ColorBounds,
    pub roi: Option<Roi>,
    pub downscale: Option<f64>,
    pub motion: MotionSettings,
}

impl Default for ProcessingSettings {
    fn default() -> Self {
        ProcessingSettings {
            frames_count: 5,
            neighbours: 8,
            window_size: 2,
            is_reduced_abs: true,
            canny_ksize: 3,
            canny_sigma: 0.05,
            canny_is_l2: true,
            normalization: 10.0,
            color_bounds: Default::default(),
            roi: None,
            downscale: None,
            motion: MotionSettings::default(),
        }
    }
}
