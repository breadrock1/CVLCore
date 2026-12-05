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
}
