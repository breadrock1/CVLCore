#![cfg(not(doctest))]

mod api;
pub use api::{
    Canny, Capture, ChainStage, ComputeStatistic, Grayscale, Processed, ReduceABS, Stage, Vibration,
};
pub use api::{ProcessingSettings, Roi};

pub mod core;
pub use core::{ColorBounds, CvlMat, Dispersion, ProcessingError, ProcessingResult, Statistic};

pub mod errors;
pub use errors::StreamError;
pub use errors::StreamResult;

pub mod stream;
pub use stream::CaptureStream;
pub use stream::StreamSource;

pub mod ui;
