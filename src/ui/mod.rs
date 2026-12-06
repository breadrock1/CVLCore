#[cfg(test)]
mod test;

mod draw;
pub use draw::{Color, Point};

mod error;
pub use error::{UiError, UiResult};

mod window;
pub use window::MainWindow;
pub use window::WindowSignals;
