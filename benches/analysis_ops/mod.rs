use std::hint::black_box;

use criterion::{criterion_group, BenchmarkId, Criterion};
use cvlcore::analysis::{
    canny_with_threshold, CannyOptions, CannyThreshold, MotionAnalyzer, MotionSettings,
};
use cvlcore::core::{gen_grayscale_frame, CvlMat};

use crate::common::load_resource_frames;

fn gray_frames() -> Vec<CvlMat> {
    load_resource_frames()
        .into_iter()
        .map(CvlMat::new)
        .map(|src| {
            let mut gray = CvlMat::default();
            gen_grayscale_frame(&src, &mut gray).expect("failed to generate grayscale frame");
            gray
        })
        .collect()
}

pub fn canny_modes_criterion(c: &mut Criterion) {
    let frames = gray_frames();
    let gray = frames.first().expect("there are no fixture frames");
    let modes = [
        ("median_sigma", CannyOptions::default()),
        (
            "otsu",
            CannyOptions {
                threshold: CannyThreshold::Otsu { low_ratio: 0.5 },
                ..Default::default()
            },
        ),
        (
            "adaptive",
            CannyOptions {
                threshold: CannyThreshold::Adaptive {
                    block_size: 5,
                    c: 0.0,
                },
                ..Default::default()
            },
        ),
        (
            "manual",
            CannyOptions {
                threshold: CannyThreshold::Manual {
                    low: 50.0,
                    high: 150.0,
                },
                ..Default::default()
            },
        ),
    ];

    let mut group = c.benchmark_group("analysis canny");
    for (name, options) in modes {
        group.bench_with_input(BenchmarkId::from_parameter(name), gray, |b, gray| {
            let mut dst = CvlMat::default();
            b.iter(|| {
                let diagnostics =
                    canny_with_threshold(black_box(gray), black_box(&mut dst), black_box(&options))
                        .expect("failed to run Canny benchmark");
                black_box(diagnostics);
            });
        });
    }
    group.finish();
}

pub fn motion_criterion(c: &mut Criterion) {
    let frames = gray_frames();
    let mut group = c.benchmark_group("analysis motion");

    for (index, frame) in frames.iter().enumerate() {
        let mut analyzer = MotionAnalyzer::new(MotionSettings::default())
            .expect("failed to create the motion analyzer");
        analyzer
            .update(frame)
            .expect("failed to warm up the motion analyzer");

        group.bench_with_input(
            BenchmarkId::from_parameter(format!("frame_{index}")),
            frame,
            |b, frame| {
                b.iter(|| {
                    let motion = analyzer
                        .update(black_box(frame))
                        .expect("failed to compute optical flow");
                    black_box(motion);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(canny_modes, canny_modes_criterion);
criterion_group!(motion, motion_criterion);
