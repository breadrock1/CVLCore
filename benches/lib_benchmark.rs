mod common;
mod core_ops;

use criterion::criterion_main;

criterion_main! {
    core_ops::grayscale,
}
