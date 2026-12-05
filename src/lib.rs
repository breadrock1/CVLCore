#![cfg(not(doctest))]

mod api;
pub use api::ChainStage;
pub use api::ProcessingSettings;

pub mod core;

pub mod errors;
pub use errors::StreamError;
pub use errors::StreamResult;

pub mod native;
pub use native::CvlMat;

pub mod stream;
pub use stream::CaptureStream;
pub use stream::StreamSource;

pub mod ui;
