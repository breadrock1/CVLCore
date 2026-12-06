#[cfg(test)]
mod test;

mod canny;
pub use canny::{canny_with_threshold, CannyDiagnostics, CannyOptions, CannyThreshold};

mod error;
pub use error::{AnalysisError, AnalysisResult};

mod helper;

mod motion;
pub use motion::{Motion, MotionAnalyzer, MotionSettings, FARNEBACK_GAUSSIAN};
