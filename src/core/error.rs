use thiserror::Error;

pub type ProcessingResult = Result<(), ProcessingError>;

#[derive(Debug, Error)]
pub enum ProcessingError {
    #[error("Caught error while computing frame vibrating pixels: {0}")]
    ComputeVibration(opencv::Error),
    #[error("Caught error while processing canny() for passed Mat: {0}")]
    GenCanny(opencv::Error),
    #[error("Caught error while processing difference for both Mats: {0}")]
    GenDifferences(opencv::Error),
    #[error("Caught error while processing distribution for passed Mat: {0}")]
    GenDistribution(opencv::Error),
    #[error("Caught error while transforming Mat to grayscale: {0}")]
    GenGrayScale(opencv::Error),
    #[error("Caught error while transforming Mat to threshold: {0}")]
    GenThreshold(opencv::Error),
    #[error("Caught error while transforming Mat to sobel: {0}")]
    GenSobel(opencv::Error),
    #[error("Caught error while computing statistics.")]
    ComputeStatistic,
    #[error("Caught error while computing frame median values.")]
    ComputeMedian,
    #[error("Caught error while processing abs() for passed Mats.")]
    GenAbs,
    #[error("The dequeue is empty")]
    DequeEmpty,
    #[error("Not enough frames in the window to compute the difference image.")]
    NotEnoughFrames,
    #[error("Caught error while processing diff() for passed Mats.")]
    ComputeAbsDiff(opencv::Error),
    #[error("Caught error while cloning Mat: {0}")]
    CloneMat(opencv::Error),
    #[error("Invalid dispersion: expected exactly 4 channel values.")]
    InvalidDispersion,
    #[error("ROI is outside the frame or has a zero size.")]
    InvalidRoi,
    #[error("Caught error while processing ROI: {0}")]
    RoiOperation(opencv::Error),
    #[error("Invalid downscale factor: expected a value in (0, 1].")]
    InvalidDownscale,
    #[error("Caught error while resizing Mat: {0}")]
    GenResize(opencv::Error),
    #[error("Caught error while computing optical flow: {0}")]
    OpticalFlow(#[from] crate::analysis::AnalysisError),
    #[error("No frame has been processed yet.")]
    NoFrame,
}
