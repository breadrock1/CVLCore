use thiserror::Error;

pub type AnalysisResult<T> = Result<T, AnalysisError>;

#[derive(Debug, Error)]
pub enum AnalysisError {
    #[error("Canny failed: {0}")]
    Canny(opencv::Error),
    #[error("Thresholding failed: {0}")]
    Threshold(opencv::Error),
    #[error("Masking failed: {0}")]
    Mask(opencv::Error),
    #[error("Optical flow failed: {0}")]
    OpticalFlow(opencv::Error),
    #[error("Unsupported input: {0}")]
    UnsupportedInput(&'static str),
    #[error("Invalid options: {0}")]
    InvalidOptions(&'static str),
}
