use std::hint::black_box;

use criterion::{criterion_group, BatchSize, Criterion};
use cvlcore::{ChainStage, CvlMat, ProcessingSettings, Roi};

use crate::common::load_resource_frames;

fn full_frame_settings() -> ProcessingSettings {
    ProcessingSettings::default()
}

fn roi_settings() -> ProcessingSettings {
    ProcessingSettings {
        roi: Some(Roi::new(0, 0, 320, 180)),
        ..Default::default()
    }
}

fn downscale_settings() -> ProcessingSettings {
    ProcessingSettings {
        downscale: Some(0.5),
        ..Default::default()
    }
}

fn roi_downscale_settings() -> ProcessingSettings {
    ProcessingSettings {
        roi: Some(Roi::new(0, 0, 320, 180)),
        downscale: Some(0.5),
        ..Default::default()
    }
}

type SettingsFactory = fn() -> ProcessingSettings;

pub fn settings_criterion(c: &mut Criterion) {
    let frames = load_resource_frames();
    let cases: [(&str, SettingsFactory); 4] = [
        ("full_frame", full_frame_settings),
        ("roi", roi_settings),
        ("downscale", downscale_settings),
        ("roi_downscale", roi_downscale_settings),
    ];

    for (name, make_settings) in cases {
        let mut group = c.benchmark_group(format!("pipeline {name}"));
        group.bench_function("15_frames", |b| {
            b.iter(|| {
                let mut chain = ChainStage::default();
                chain.with_settings(make_settings());

                for frame in &frames {
                    let result = chain
                        .with_frame(CvlMat::new(frame.clone()))
                        .process()
                        .grayscale()
                        .canny()
                        .reduce_abs()
                        .vibration()
                        .statistic();
                    let _ = black_box(result.get_result());
                }
            });
        });
        group.finish();
    }
}

pub fn steady_state_criterion(c: &mut Criterion) {
    let frames = load_resource_frames();
    let cases: [(&str, SettingsFactory); 4] = [
        ("full_frame", full_frame_settings),
        ("roi", roi_settings),
        ("downscale", downscale_settings),
        ("roi_downscale", roi_downscale_settings),
    ];

    for (name, make_settings) in cases {
        let mut group = c.benchmark_group(format!("pipeline steady {name}"));
        group.bench_function("single_frame", |b| {
            let mut chain = ChainStage::default();
            chain.with_settings(make_settings());

            for frame in frames.iter().take(10) {
                let result = chain
                    .with_frame(CvlMat::new(frame.clone()))
                    .process()
                    .grayscale()
                    .canny()
                    .reduce_abs()
                    .vibration()
                    .statistic();
                let _ = black_box(result.get_result());
            }

            let template = &frames[10];
            b.iter_batched(
                || CvlMat::new(template.clone()),
                |frame| {
                    let result = chain
                        .with_frame(frame)
                        .process()
                        .grayscale()
                        .canny()
                        .reduce_abs()
                        .vibration()
                        .statistic();
                    let _ = black_box(result.get_result());
                },
                BatchSize::LargeInput,
            );
        });
        group.finish();
    }
}

criterion_group!(settings, settings_criterion, steady_state_criterion);
