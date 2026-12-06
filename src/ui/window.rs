use opencv::core::Scalar;
use opencv::highgui::{destroy_window, imshow, named_window, wait_key};
use opencv::highgui::{WINDOW_AUTOSIZE, WINDOW_GUI_NORMAL};
use opencv::imgproc::{arrowed_line as cv_arrowed_line, put_text as cv_put_text};
use opencv::imgproc::{FONT_HERSHEY_SIMPLEX, LINE_AA};

use super::draw::{Color, Point};
use crate::core::CvlMat;
use crate::ui::{UiError, UiResult};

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
