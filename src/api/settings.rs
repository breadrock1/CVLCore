use crate::native::ColorBounds;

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
        }
    }
}
