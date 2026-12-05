mod common;
mod opencv_native;

use criterion::criterion_main;

criterion_main! {
    opencv_native::grayscale,
}
