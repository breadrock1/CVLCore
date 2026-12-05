mod common;
use common::load_resource_frames;
use common::load_and_preprocess_frames;

use cvlcore::native::*;
use opencv::core::MatTraitConst;

const THRESHOLD_VALUE: f64 = 100.0;
const THRESHOLD_MAXVAL: f64 = 255.0;
const CANNY_LOW: f64 = 100.0;
const CANNY_HIGH: f64 = 255.0;
const CANNY_SIZE: i32 = 3;
const CANNY_SIGMA: f64 = 0.5;
const CANNY_L2_ENABLED: bool = true;


#[test]
pub fn test_grayscale() {
    let frames = load_resource_frames();
    let mat = frames.first().expect("there are no frame matrix");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv)
        .expect("failed to generate grayscale frame");

    assert_eq!(gray_clv.frame().channels(), 1);
    assert_eq!(gray_clv.frame().dims(), 2);
}

#[test]
fn test_threshold() {
    let frames = load_resource_frames();
    let mat = frames.first().expect("there are no frame matrix");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv)
        .expect("failed to generate grayscale frame");

    let mut thresh_cvl = CvlMat::default();
    gen_threshold_frame(&gray_clv, &mut thresh_cvl, THRESHOLD_VALUE, THRESHOLD_MAXVAL)
        .expect("failed to generate threshold");

    assert_eq!(thresh_cvl.frame().channels(), 1);
    assert_eq!(thresh_cvl.frame().dims(), 2);
}

#[test]
fn test_canny() {
    let frames = load_resource_frames();
    let mat = frames.first().expect("there are no frame matrix");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv)
        .expect("failed to generate grayscale frame");

    let mut canny_cvl = CvlMat::default();
    gen_canny_frame(&gray_clv, &mut canny_cvl, CANNY_LOW, CANNY_HIGH, CANNY_SIZE, CANNY_L2_ENABLED)
        .expect("failed to generate canny");

    assert_eq!(canny_cvl.frame().channels(), 1);
    assert_eq!(canny_cvl.frame().dims(), 2);
}

#[test]
fn test_canny_by_sigma() {
    let frames = load_resource_frames();
    let mat = frames.first().expect("there are no frame matrix");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv)
        .expect("failed to generate grayscale frame");

    let mut canny_cvl = CvlMat::default();
    gen_canny_frame_by_sigma(&gray_clv, &mut canny_cvl, CANNY_SIZE, CANNY_SIGMA, CANNY_L2_ENABLED)
        .expect("failed to generate canny");

    assert_eq!(canny_cvl.frame().channels(), 1);
    assert_eq!(canny_cvl.frame().dims(), 2);
}

#[test]
fn test_distribution() {
    let frames = load_resource_frames();
    let mat = frames.first().expect("there are no frame matrix");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv)
        .expect("failed to generate grayscale frame");

    let mut distr_cvl = CvlMat::default();
    gen_distribution_frame(&gray_clv, &mut distr_cvl, THRESHOLD_VALUE, THRESHOLD_MAXVAL)
        .expect("failed to generate distribution");

    assert_eq!(distr_cvl.frame().channels(), 3);
    assert_eq!(distr_cvl.frame().dims(), 2);
}

#[test]
fn test_compute_median() {
    let frames = load_resource_frames();
    let mat = frames.first().expect("there are no frame matrix");
    let src_cvl = CvlMat::new(mat.clone());


    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv)
        .expect("failed to generate grayscale frame");

    let median = calculate_mat_median(&gray_clv).expect("failed to compute median");
    assert_eq!(median, 194.86283854166666);
}

#[test]
fn test_diff_frame() {
    let frames = load_and_preprocess_frames();

    let abs_frame = gen_abs_frame(&frames).unwrap();
    assert_eq!(abs_frame.frame().channels(), 1);
    assert_eq!(abs_frame.frame().dims(), 2);
}

#[test]
fn test_diff_frame_reduce() {
    let frames = load_and_preprocess_frames();

    let abs_frame = gen_abs_frame_reduce(&frames).unwrap();
    assert_eq!(abs_frame.frame().channels(), 1);
    assert_eq!(abs_frame.frame().dims(), 2);
}

#[test]
fn test_diff_frame_accuracy() {
    let frames = load_and_preprocess_frames();

    let abs_frame = gen_abs_frame(&frames).unwrap();
    let abs_frame_reduce = gen_abs_frame_reduce(&frames).unwrap();

    let abs_mean = calculate_mat_median(&abs_frame).unwrap();
    let abs_mean_reduce = calculate_mat_median(&abs_frame_reduce).unwrap();

    println!("ABS: {}\nABS (Reduce): {}\n", abs_mean, abs_mean_reduce);
    assert_ne!(abs_mean, abs_mean_reduce);
}

#[test]
fn test_compute_vibrating() {
    let frames = load_and_preprocess_frames();

    let mut result = CvlMat::default();
    let color_bounds = ColorBounds::default();
    let abs_frame = gen_abs_frame_reduce(&frames).expect("failed to gen abs");
    compute_vibration(&abs_frame, &mut result, 8, 2, &color_bounds).unwrap();
    assert_eq!(result.frame().channels(), 4);
    assert_eq!(result.frame().dims(), 2);
}

#[test]
fn test_chain_statistic() {
    let stat_1 = Statistic::new(354, 256, 129, 80);
    let stat_2 = Statistic::new(879, 567, 280, 143);
    let stat_3 = Statistic::new(657, 452, 456, 111);
    let stat_4 = Statistic::new(200, 190, 160, 78);
    let stat_5 = Statistic::new(123, 100, 98, 65);

    let stat_list = vec![&stat_1, &stat_2, &stat_3, &stat_4, &stat_5];
    let dispersion = compute_statistic(stat_list, 10.0);
    assert_eq!(dispersion.ch1, 83.06088);
    assert_eq!(dispersion.ch2, 51.591084);
    assert_eq!(dispersion.ch3, 52.43205);
    assert_eq!(dispersion.ch4, 15.147937);
}
