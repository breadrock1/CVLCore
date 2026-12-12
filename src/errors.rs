use thiserror::Error;

pub type StreamResult<T> = Result<T, StreamError>;

#[derive(Debug, Error)]
pub enum StreamError {
    #[error("Caught error while opening video stream.")]
    OpenStream(String),
    #[error("Caught error while closing video stream.")]
    CloseStream,
    #[error("Not supported video stream source.")]
    UnsupportedSource,
    #[error("Caught error while reading next frame of stream.")]
    NextFrameError,
    #[error("UI error: {0}")]
    UIError(String),
}
