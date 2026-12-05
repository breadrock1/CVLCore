mod canny;
mod error;
mod motion;

pub use canny::{canny_with_threshold, CannyDiagnostics, CannyOptions, CannyThreshold};
pub use error::AnalysisError;
pub use motion::{Motion, MotionAnalyzer, MotionSettings, FARNEBACK_GAUSSIAN};
