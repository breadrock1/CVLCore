mod analysis_ops;
mod common;
mod container_ops;
mod core_ops;
mod pipeline_ops;

use criterion::criterion_main;

criterion_main! {
    core_ops::grayscale,
    core_ops::statistics,
    container_ops::deque,
    analysis_ops::canny_modes,
    analysis_ops::motion,
    pipeline_ops::settings,
}
