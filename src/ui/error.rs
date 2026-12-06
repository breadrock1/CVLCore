pub type UiResult<T> = Result<T, UiError>;

#[derive(Debug, thiserror::Error)]
#[error("UI drawing failed: {0}")]
pub struct UiError(String);

impl UiError {
    pub(crate) fn from_opencv(error: opencv::Error) -> Self {
        UiError(error.to_string())
    }
}
