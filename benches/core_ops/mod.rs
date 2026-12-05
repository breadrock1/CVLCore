use std::hint::black_box;

use criterion::{criterion_group, BenchmarkId, Criterion};
use cvlcore::core::*;
use opencv::core::{Mat, MatTraitConst, Rect};
use opencv::imgproc::INTER_AREA;

use crate::common::load_resource_frames;

const THRESHOLD_VALUE: f64 = 100.0;
const THRESHOLD_MAXVAL: f64 = 255.0;
const CANNY_LOW: f64 = 100.0;
const CANNY_HIGH: f64 = 255.0;
const CANNY_SIZE: i32 = 3;
const CANNY_SIGMA: f64 = 0.5;
const CANNY_L2_ENABLED: bool = true;

pub fn core_ops_criterion(c: &mut Criterion) {
    let mut group = c.benchmark_group("core opencv benchmark");

    let frames = load_resource_frames();
    for (index, frame) in frames.iter().enumerate() {
        let gray_bench_id = BenchmarkId::from_parameter(format!("grayscale_test_{}", index));
        group.bench_with_input(gray_bench_id, &frame, |b, &frame| {
            b.iter(|| grayscale_test(frame))
        });

        let thresh_bench_id = BenchmarkId::from_parameter(format!("threshold_test_{}", index));
        group.bench_with_input(thresh_bench_id, &frame, |b, &frame| {
            b.iter(|| threshold_test(frame))
        });

        let canny_bench_id = BenchmarkId::from_parameter(format!("canny_test_{}", index));
        group.bench_with_input(canny_bench_id, &frame, |b, &frame| {
            b.iter(|| canny_test(frame))
        });

        let canny_sigma_bench_id =
            BenchmarkId::from_parameter(format!("canny_sigma_test_{}", index));
        group.bench_with_input(canny_sigma_bench_id, &frame, |b, &frame| {
            b.iter(|| canny_by_sigma_test(frame))
        });

        let compute_median_id =
            BenchmarkId::from_parameter(format!("compute_median_test_{}", index));
        group.bench_with_input(compute_median_id, &frame, |b, &frame| {
            b.iter(|| compute_median_test(frame))
        });

        let distribution_id = BenchmarkId::from_parameter(format!("distribution_test_{}", index));
        group.bench_with_input(distribution_id, &frame, |b, &frame| {
            b.iter(|| distribution_test(frame))
        });

        let resize_id = BenchmarkId::from_parameter(format!("resize_test_{}", index));
        group.bench_with_input(resize_id, &frame, |b, &frame| b.iter(|| resize_test(frame)));

        let roi = Mat::roi(frame, Rect::new(0, 0, frame.cols() / 2, frame.rows() / 2))
            .expect("failed to create a grayscale ROI");
        let roi_cvl = CvlMat::new(roi.clone_pointee());
        let grayscale_roi_id = BenchmarkId::from_parameter(format!("grayscale_roi_test_{}", index));
        group.bench_with_input(grayscale_roi_id, &roi_cvl, |b, roi| {
            let mut dst = CvlMat::default();
            b.iter(|| {
                gen_grayscale_frame(black_box(roi), black_box(&mut dst))
                    .expect("failed to generate ROI grayscale frame")
            });
        });
    }
}

pub fn statistic_criterion(c: &mut Criterion) {
    let history = [
        Statistic::new(354, 256, 129, 80),
        Statistic::new(879, 567, 280, 143),
        Statistic::new(657, 452, 456, 111),
        Statistic::new(200, 190, 160, 78),
        Statistic::new(123, 100, 98, 65),
    ];

    let mut group = c.benchmark_group("core statistics");
    group.bench_function("compute_statistic_5", |b| {
        b.iter(|| black_box(compute_statistic(black_box(&history), black_box(10.0))));
    });
    group.finish();
}

pub fn dequeue_criterion(c: &mut Criterion) {
    let mut group = c.benchmark_group("dequeue benchmark");

    let frames = load_resource_frames()
        .into_iter()
        .map(CvlMat::new)
        .map(|m| {
            let mut gray_cvl = CvlMat::default();
            gen_grayscale_frame(&m, &mut gray_cvl).expect("failed to generate grays frame");
            gray_cvl
        })
        .map(|m| {
            let mut canny_cvl = CvlMat::default();
            gen_canny_frame_by_sigma(
                &m,
                &mut canny_cvl,
                CANNY_SIZE,
                CANNY_SIGMA,
                CANNY_L2_ENABLED,
            )
            .expect("failed to generate canny frame");
            canny_cvl
        })
        // .map(Rc::new)
        .collect::<Vec<CvlMat>>();

    let diff_reduce_id = BenchmarkId::from_parameter("diff_reduce_test");
    group.bench_with_input(diff_reduce_id, &frames, |b, cvls| {
        b.iter(|| diff_reduce_test(cvls))
    });

    let diff_frame_id = BenchmarkId::from_parameter("diff_frame_test");
    group.bench_with_input(diff_frame_id, &frames, |b, cvls| {
        b.iter(|| diff_frame_test(cvls))
    });

    let compute_vibro_id = BenchmarkId::from_parameter("compute_vibro_test");
    group.bench_with_input(compute_vibro_id, &frames, |b, cvls| {
        b.iter(|| compute_vibrating_test(cvls))
    });
}

fn grayscale_test(frame: &Mat) {
    let mut dst_vcl = CvlMat::default();
    let src_cvl = CvlMat::new(frame.clone());
    gen_grayscale_frame(&src_cvl, &mut dst_vcl).expect("failed to generate grayscale frame");
}

fn threshold_test(frame: &Mat) {
    let mut gray_vcl = CvlMat::default();
    let src_cvl = CvlMat::new(frame.clone());
    gen_grayscale_frame(&src_cvl, &mut gray_vcl).expect("failed to generate threshold frame");

    let mut dst_vcl = CvlMat::default();
    gen_threshold_frame(&gray_vcl, &mut dst_vcl, THRESHOLD_VALUE, THRESHOLD_MAXVAL)
        .expect("failed to generate threshold frame");
}

fn canny_test(frame: &Mat) {
    let mut gray_vcl = CvlMat::default();
    let src_cvl = CvlMat::new(frame.clone());
    gen_grayscale_frame(&src_cvl, &mut gray_vcl).expect("failed to generate threshold frame");

    let mut dst_vcl = CvlMat::default();
    gen_canny_frame(
        &gray_vcl,
        &mut dst_vcl,
        CANNY_LOW,
        CANNY_HIGH,
        CANNY_SIZE,
        CANNY_L2_ENABLED,
    )
    .expect("failed to generate threshold frame");
}

fn canny_by_sigma_test(frame: &Mat) {
    let mut gray_vcl = CvlMat::default();
    let src_cvl = CvlMat::new(frame.clone());
    gen_grayscale_frame(&src_cvl, &mut gray_vcl).expect("failed to generate threshold frame");

    let mut dst_vcl = CvlMat::default();
    gen_canny_frame_by_sigma(
        &gray_vcl,
        &mut dst_vcl,
        CANNY_SIZE,
        CANNY_SIGMA,
        CANNY_L2_ENABLED,
    )
    .expect("failed to generate threshold frame");
}

fn compute_median_test(frame: &Mat) {
    let mut gray_vcl = CvlMat::default();
    let src_cvl = CvlMat::new(frame.clone());
    gen_grayscale_frame(&src_cvl, &mut gray_vcl).expect("failed to generate threshold frame");

    calculate_mat_median(&gray_vcl).expect("failed to compute median frame");
}

fn distribution_test(frame: &Mat) {
    let mut gray_vcl = CvlMat::default();
    let src_cvl = CvlMat::new(frame.clone());
    gen_grayscale_frame(&src_cvl, &mut gray_vcl).expect("failed to generate grayscale frame");

    let mut dst_vcl = CvlMat::default();
    gen_distribution_frame(&gray_vcl, &mut dst_vcl, THRESHOLD_VALUE, THRESHOLD_MAXVAL)
        .expect("failed to generate distribution frame");
}

fn resize_test(frame: &Mat) {
    let src_cvl = CvlMat::new(frame.clone());
    let mut dst_vcl = CvlMat::default();
    gen_resized_frame(
        &src_cvl,
        &mut dst_vcl,
        frame.rows() / 2,
        frame.cols() / 2,
        INTER_AREA,
    )
    .expect("failed to resize frame");
}

fn diff_frame_test(frames: &[CvlMat]) {
    gen_abs_frame(frames).expect("failed to generate canny frame");
}

fn diff_reduce_test(frames: &[CvlMat]) {
    gen_abs_frame_reduce(frames).expect("failed to generate canny frame");
}

fn compute_vibrating_test(frames: &[CvlMat]) {
    let color_bounds = ColorBounds::default();
    let abs_frame = gen_abs_frame_reduce(frames).expect("failed to generate canny frame");

    let mut dst_cvl = CvlMat::default();
    compute_vibration(&abs_frame, &mut dst_cvl, 8, 2, &color_bounds)
        .expect("failed to compute vibration");
}

criterion_group!(grayscale, core_ops_criterion, dequeue_criterion);
criterion_group!(statistics, statistic_criterion);
