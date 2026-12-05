use opencv::core::Scalar;
use opencv::highgui::{destroy_window, imshow, named_window, wait_key};
use opencv::highgui::{WINDOW_AUTOSIZE, WINDOW_GUI_NORMAL};
use opencv::imgproc::{
    arrowed_line as cv_arrowed_line, put_text as cv_put_text, FONT_HERSHEY_SIMPLEX, LINE_AA,
};

use super::draw::{Color, Point, UiError, UiResult};
use crate::core::CvlMat;

pub enum WindowSignals {
    CLoseApplication,
    KeepProcessing,
}

pub struct MainWindow {
    title: String,
    window_flags: i32,
}

impl MainWindow {
    pub fn new(title: &str) -> Self {
        MainWindow {
            title: title.to_string(),
            window_flags: WINDOW_AUTOSIZE | WINDOW_GUI_NORMAL,
        }
    }

    pub fn create_window(&self) {
        let name = &self.title.as_str();
        named_window(name, self.window_flags).unwrap();
    }

    pub fn close_window(&self) {
        let name = &self.title.as_str();
        destroy_window(name).unwrap();
    }

    pub fn show_frame(&self, frame: &CvlMat) {
        let name = &self.title.as_str();
        imshow(name, frame.frame()).unwrap();
    }

    pub fn wait_event(&self) -> WindowSignals {
        match wait_key(10).unwrap() {
            113 => WindowSignals::CLoseApplication,
            _ => WindowSignals::KeepProcessing,
        }
    }

    /// Draws `text` on `frame` using the default Hershey font and antialiasing.
    pub fn put_text(
        &self,
        frame: &mut CvlMat,
        text: &str,
        origin: Point,
        font_scale: f64,
        color: Color,
        thickness: i32,
    ) -> UiResult<()> {
        cv_put_text(
            frame.frame_mut(),
            text,
            opencv::core::Point::new(origin.x, origin.y),
            FONT_HERSHEY_SIMPLEX,
            font_scale,
            scalar(color),
            thickness,
            LINE_AA,
            false,
        )
        .map_err(UiError::from_opencv)
    }

    /// Draws an antialiased arrow from `from` to `to` on `frame`.
    pub fn arrowed_line(
        &self,
        frame: &mut CvlMat,
        from: Point,
        to: Point,
        color: Color,
        thickness: i32,
    ) -> UiResult<()> {
        cv_arrowed_line(
            frame.frame_mut(),
            opencv::core::Point::new(from.x, from.y),
            opencv::core::Point::new(to.x, to.y),
            scalar(color),
            thickness,
            LINE_AA,
            0,
            0.2,
        )
        .map_err(UiError::from_opencv)
    }
}

fn scalar(color: Color) -> Scalar {
    Scalar::new(color.blue, color.green, color.red, color.alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::CvlMat;
    use opencv::core::{Mat, Scalar, CV_8UC3};
    use rstest::rstest;

    fn canvas() -> CvlMat {
        CvlMat::new(
            Mat::new_rows_cols_with_default(32, 32, CV_8UC3, Scalar::all(0.0))
                .expect("failed to create a drawing canvas"),
        )
    }

    fn sum(frame: &CvlMat) -> f64 {
        opencv::core::sum_elems(frame.frame())
            .expect("failed to sum the drawing canvas")
            .0
            .iter()
            .sum()
    }

    #[rstest]
    fn test_put_text_changes_pixels() {
        let window = MainWindow::new("test");
        let mut frame = canvas();
        let before = sum(&frame);

        window
            .put_text(&mut frame, "ok", Point::new(2, 20), 0.8, Color::GREEN, 1)
            .expect("failed to draw text");

        assert_ne!(sum(&frame), before);
    }

    #[rstest]
    fn test_arrowed_line_changes_pixels() {
        let window = MainWindow::new("test");
        let mut frame = canvas();
        let before = sum(&frame);

        window
            .arrowed_line(
                &mut frame,
                Point::new(2, 2),
                Point::new(30, 30),
                Color::RED,
                1,
            )
            .expect("failed to draw an arrow");

        assert_ne!(sum(&frame), before);
    }
}
