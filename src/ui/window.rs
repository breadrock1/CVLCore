use opencv::core::Scalar;
use opencv::highgui::{destroy_window, imshow, named_window, wait_key};
use opencv::highgui::{WINDOW_AUTOSIZE, WINDOW_GUI_NORMAL};
use opencv::imgproc::{arrowed_line as cv_arrowed_line, put_text as cv_put_text};
use opencv::imgproc::{FONT_HERSHEY_SIMPLEX, LINE_AA};

use super::draw::{Color, Point};
use crate::core::CvlMat;
use crate::{StreamError, StreamResult};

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

    pub fn create_window(&self) -> StreamResult<()> {
        let name = &self.title.as_str();
        if let Err(err) = named_window(name, self.window_flags) {
            let msg = format!("unable to create window: {}", err);
            return Err(StreamError::UIError(msg));
        }

        Ok(())
    }

    pub fn close_window(&self) -> StreamResult<()> {
        let name = &self.title.as_str();
        if let Err(err) = destroy_window(name) {
            let msg = format!("unable to destroy window: {}", err);
            return Err(StreamError::UIError(msg));
        }

        Ok(())
    }

    pub fn show_frame(&self, frame: &CvlMat) -> StreamResult<()> {
        let name = &self.title.as_str();
        if let Err(err) = imshow(name, frame.frame()) {
            let msg = format!("unable to show frame: {}", err);
            return Err(StreamError::UIError(msg));
        }

        Ok(())
    }

    pub fn wait_event(&self) -> StreamResult<WindowSignals> {
        wait_key(10)
            .map(|signal| match signal {
                113 => WindowSignals::CLoseApplication,
                _ => WindowSignals::KeepProcessing,
            })
            .map_err(|err| StreamError::UIError(err.to_string()))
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
    ) -> StreamResult<()> {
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
        .map_err(from_opencv)
    }

    /// Draws an antialiased arrow from `from` to `to` on `frame`.
    pub fn arrowed_line(
        &self,
        frame: &mut CvlMat,
        from: Point,
        to: Point,
        color: Color,
        thickness: i32,
    ) -> StreamResult<()> {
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
        .map_err(from_opencv)
    }
}

fn scalar(color: Color) -> Scalar {
    Scalar::new(color.blue, color.green, color.red, color.alpha)
}

fn from_opencv(error: opencv::Error) -> StreamError {
    StreamError::UIError(error.to_string())
}
