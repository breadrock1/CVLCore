/// A point in image coordinates. Hides OpenCV's point type from the public API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub const fn new(x: i32, y: i32) -> Self {
        Point { x, y }
    }
}

/// An RGBA color in OpenCV channel order. Hides OpenCV's `Scalar` from the public API.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    pub blue: f64,
    pub green: f64,
    pub red: f64,
    pub alpha: f64,
}

impl Color {
    pub const fn bgr(blue: f64, green: f64, red: f64) -> Self {
        Color {
            blue,
            green,
            red,
            alpha: 0.0,
        }
    }

    pub const GREEN: Color = Color::bgr(0.0, 255.0, 0.0);
    pub const RED: Color = Color::bgr(0.0, 0.0, 255.0);
    pub const WHITE: Color = Color::bgr(255.0, 255.0, 255.0);
    pub const BLACK: Color = Color::bgr(0.0, 0.0, 0.0);
}

/// Error returned by UI drawing helpers. The OpenCV error type is not exposed.
#[derive(Debug, thiserror::Error)]
#[error("UI drawing failed: {0}")]
pub struct UiError(String);

impl UiError {
    pub(crate) fn from_opencv(error: opencv::Error) -> Self {
        UiError(error.to_string())
    }
}

/// Result type used by [`MainWindow`](super::MainWindow) drawing helpers.
pub type UiResult<T> = Result<T, UiError>;
