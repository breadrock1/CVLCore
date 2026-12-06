use std::path::Path;

use opencv::core::Mat;
use opencv::core::MatTraitConst;
use opencv::imgcodecs::imread;
use rstest::{fixture, rstest};

use crate::core::*;

const THRESHOLD_VALUE: f64 = 100.0;
const THRESHOLD_MAXVAL: f64 = 255.0;
const CANNY_LOW: f64 = 100.0;
const CANNY_HIGH: f64 = 255.0;
const CANNY_SIZE: i32 = 3;
const CANNY_SIGMA: f64 = 0.5;
const CANNY_L2_ENABLED: bool = true;

fn file_index(path: &Path) -> u32 {
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.rsplit('_').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

pub(crate) fn load_resource_frames() -> Vec<Mat> {
    let flags = 3;
    let resources = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/resources");
    let mut paths: Vec<_> = resources
        .read_dir()
        .expect("failed to read tests/resources")
        .map(|entry| entry.expect("failed to read a directory entry"))
        .map(|f| f.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("test_file_"))
        })
        .collect();

    paths.sort_by_key(|p| file_index(p));

    paths
        .into_iter()
        .map(|p| {
            let path = p.to_str().expect("fixture path is not valid UTF-8");
            imread(path, flags).expect("failed to read a fixture image")
        })
        .collect()
}

pub(crate) fn load_and_preprocess_frames() -> Vec<CvlMat> {
    load_resource_frames()
        .into_iter()
        .map(CvlMat::new)
        .map(|m| {
            let mut gray_cvl = CvlMat::default();
            gen_grayscale_frame(&m, &mut gray_cvl).expect("failed to generate gray frame");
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
            .expect("failed to generate canny");
            canny_cvl
        })
        .collect::<Vec<CvlMat>>()
}

#[fixture]
fn frames() -> Vec<Mat> {
    load_resource_frames()
}

#[fixture]
fn preprocessed_frames() -> Vec<CvlMat> {
    load_and_preprocess_frames()
}

fn gray_mat(rows: i32, cols: i32, value: f64) -> CvlMat {
    use opencv::core::{Mat, Scalar, CV_8UC1};
    CvlMat::new(
        Mat::new_rows_cols_with_default(rows, cols, CV_8UC1, Scalar::all(value))
            .expect("failed to create a gray Mat"),
    )
}

#[rstest]
fn test_grayscale(frames: Vec<Mat>) {
    let mat = frames.first().expect("there are no frame matrices");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv).expect("failed to generate grayscale frame");

    assert_eq!(gray_clv.frame().channels(), 1);
    assert_eq!(gray_clv.frame().dims(), 2);
}

#[rstest]
fn test_threshold(frames: Vec<Mat>) {
    let mat = frames.first().expect("there are no frame matrices");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv).expect("failed to generate grayscale frame");

    let mut thresh_cvl = CvlMat::default();
    gen_threshold_frame(
        &gray_clv,
        &mut thresh_cvl,
        THRESHOLD_VALUE,
        THRESHOLD_MAXVAL,
    )
    .expect("failed to generate threshold");

    assert_eq!(thresh_cvl.frame().channels(), 1);
    assert_eq!(thresh_cvl.frame().dims(), 2);
}

#[rstest]
fn test_canny(frames: Vec<Mat>) {
    let mat = frames.first().expect("there are no frame matrices");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv).expect("failed to generate grayscale frame");

    let mut canny_cvl = CvlMat::default();
    gen_canny_frame(
        &gray_clv,
        &mut canny_cvl,
        CANNY_LOW,
        CANNY_HIGH,
        CANNY_SIZE,
        CANNY_L2_ENABLED,
    )
    .expect("failed to generate canny");

    assert_eq!(canny_cvl.frame().channels(), 1);
    assert_eq!(canny_cvl.frame().dims(), 2);
}

#[rstest]
fn test_canny_by_sigma(frames: Vec<Mat>) {
    let mat = frames.first().expect("there are no frame matrices");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv).expect("failed to generate grayscale frame");

    let mut canny_cvl = CvlMat::default();
    gen_canny_frame_by_sigma(
        &gray_clv,
        &mut canny_cvl,
        CANNY_SIZE,
        CANNY_SIGMA,
        CANNY_L2_ENABLED,
    )
    .expect("failed to generate canny");

    assert_eq!(canny_cvl.frame().channels(), 1);
    assert_eq!(canny_cvl.frame().dims(), 2);
}

#[rstest]
fn test_distribution(frames: Vec<Mat>) {
    let mat = frames.first().expect("there are no frame matrices");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv).expect("failed to generate grayscale frame");

    let mut distr_cvl = CvlMat::default();
    gen_distribution_frame(&gray_clv, &mut distr_cvl, THRESHOLD_VALUE, THRESHOLD_MAXVAL)
        .expect("failed to generate distribution");

    assert_eq!(distr_cvl.frame().channels(), 3);
    assert_eq!(distr_cvl.frame().dims(), 2);
}

#[rstest]
fn test_compute_median(frames: Vec<Mat>) {
    let mat = frames.first().expect("there are no frame matrices");
    let src_cvl = CvlMat::new(mat.clone());

    let mut gray_clv = CvlMat::default();
    gen_grayscale_frame(&src_cvl, &mut gray_clv).expect("failed to generate grayscale frame");

    let median = calculate_mat_median(&gray_clv).expect("failed to compute median");
    assert!((median - 194.86283854166666).abs() < 1e-4);
}

#[rstest]
fn test_diff_frame(preprocessed_frames: Vec<CvlMat>) {
    let abs_frame = gen_abs_frame(&preprocessed_frames).expect("failed to generate abs frame");
    assert_eq!(abs_frame.frame().channels(), 1);
    assert_eq!(abs_frame.frame().dims(), 2);
}

#[rstest]
fn test_diff_frame_reduce(preprocessed_frames: Vec<CvlMat>) {
    let abs_frame = gen_abs_frame_reduce(&preprocessed_frames).expect("failed to reduce abs frame");
    assert_eq!(abs_frame.frame().channels(), 1);
    assert_eq!(abs_frame.frame().dims(), 2);
}

#[rstest]
fn test_diff_frame_accuracy(preprocessed_frames: Vec<CvlMat>) {
    let abs_frame = gen_abs_frame(&preprocessed_frames).expect("failed to generate abs frame");
    let abs_frame_reduce =
        gen_abs_frame_reduce(&preprocessed_frames).expect("failed to reduce abs frame");

    let abs_mean = calculate_mat_median(&abs_frame).expect("failed to compute abs median");
    let abs_mean_reduce =
        calculate_mat_median(&abs_frame_reduce).expect("failed to compute reduced median");

    println!("ABS: {}\nABS (Reduce): {}\n", abs_mean, abs_mean_reduce);
    assert_ne!(abs_mean, abs_mean_reduce);
}

#[rstest]
fn test_compute_vibrating(preprocessed_frames: Vec<CvlMat>) {
    let mut result = CvlMat::default();
    let color_bounds = ColorBounds::default();
    let abs_frame =
        gen_abs_frame_reduce(&preprocessed_frames).expect("failed to generate abs frame");
    compute_vibration(&abs_frame, &mut result, 8, 2, &color_bounds)
        .expect("failed to compute vibration");
    assert_eq!(result.frame().channels(), 4);
    assert_eq!(result.frame().dims(), 2);
}

#[rstest]
fn test_chain_statistic() {
    let stat_list = [
        Statistic::new(354, 256, 129, 80),
        Statistic::new(879, 567, 280, 143),
        Statistic::new(657, 452, 456, 111),
        Statistic::new(200, 190, 160, 78),
        Statistic::new(123, 100, 98, 65),
    ];
    let dispersion = compute_statistic(&stat_list, 10.0);
    assert!((dispersion.ch1 - 63.66013).abs() < 1e-3);
    assert!((dispersion.ch2 - 38.416664).abs() < 1e-3);
    assert!((dispersion.ch3 - 29.318117).abs() < 1e-3);
    assert!((dispersion.ch4 - 6.3033325).abs() < 1e-3);
}

#[rstest]
fn test_abs_frame_empty() {
    assert!(matches!(
        gen_abs_frame(&[]),
        Err(ProcessingError::DequeEmpty)
    ));
}

#[rstest]
fn test_abs_frame_single_returns_clone() {
    let frame = gray_mat(4, 4, 3.0);
    let result = gen_abs_frame(std::slice::from_ref(&frame)).expect("failed to clone single frame");
    assert_eq!(result.rows(), 4);
    assert_eq!(result.columns(), 4);
}

#[rstest]
fn test_abs_frame_reduce_empty() {
    assert!(matches!(
        gen_abs_frame_reduce(&[]),
        Err(ProcessingError::GenAbs)
    ));
}

#[rstest]
#[case(false)]
#[case(true)]
fn test_abs_frame_mismatched_sizes_is_error(#[case] reduce: bool) {
    let frames = [gray_mat(4, 4, 0.0), gray_mat(5, 5, 0.0)];
    let result = if reduce {
        gen_abs_frame_reduce(&frames)
    } else {
        gen_abs_frame(&frames)
    };

    assert!(matches!(result, Err(ProcessingError::GenDifferences(_))));
}

#[rstest]
fn test_median_uniform() {
    assert_eq!(calculate_mat_median(&gray_mat(4, 4, 7.0)), Some(7.0));
}

#[rstest]
fn test_median_empty_is_none() {
    assert_eq!(calculate_mat_median(&CvlMat::default()), None);
}

#[rstest]
#[case(10.0, 0)]
#[case(150.0, 16)]
fn test_threshold_below_and_above(#[case] value: f64, #[case] expected_count: i32) {
    let mut dst = CvlMat::default();
    gen_threshold_frame(&gray_mat(4, 4, value), &mut dst, 100.0, 255.0)
        .expect("failed to generate threshold");
    assert_eq!(
        opencv::core::count_non_zero(dst.frame()).expect("failed to count non-zero pixels"),
        expected_count
    );
}

#[rstest]
fn test_color_bounds() {
    let bounds = ColorBounds::new(1, 2, 3, 4);
    assert_eq!(
        (bounds.get(1), bounds.get(2), bounds.get(3), bounds.get(4)),
        (1, 2, 3, 4)
    );
    assert_eq!(bounds.get(0), 0);
    assert_eq!(bounds.get(5), 0);
    let default = ColorBounds::default();
    assert_eq!((default.get(1), default.get(4)), (8, 11));
}

#[rstest]
fn test_cvlmat_accessors() {
    let mat = gray_mat(3, 4, 7.0);
    assert_eq!(
        (mat.rows(), mat.columns(), mat.channels(), mat.dims()),
        (3, 4, 1, 2)
    );
    assert_eq!(
        mat.to_f64_vec().expect("failed to convert Mat to f64 vec"),
        vec![7.0; 12]
    );
    let mut target = gray_mat(2, 2, 1.0);
    target.set_frame(mat.frame().clone());
    assert_eq!(target.rows(), 3);
    target.set_statistic(Statistic::new(1, 2, 3, 4));
    assert_eq!(target.statistic().expect("statistic is missing").ch4, 4);
}

#[rstest]
fn test_cvlmat_scalar_vec() {
    use opencv::core::{Mat, Scalar, CV_64FC4};
    let mat = CvlMat::new(
        Mat::new_rows_cols_with_default(2, 3, CV_64FC4, Scalar::all(0.0))
            .expect("failed to create a CV_64FC4 Mat"),
    );
    assert_eq!(mat.to_scalar_vec().len(), 2 * 3 * 4);
}

#[rstest]
fn test_vibration_zero_frame() {
    let mut dst = CvlMat::default();
    compute_vibration(
        &gray_mat(5, 5, 0.0),
        &mut dst,
        8,
        2,
        &ColorBounds::default(),
    )
    .expect("failed to compute zero-frame vibration");
    assert_eq!((dst.channels(), dst.dims()), (4, 2));
    let stat = dst.statistic().expect("vibration statistic is missing");
    assert_eq!((stat.ch1, stat.ch2, stat.ch3, stat.ch4), (0, 0, 0, 0));
}

#[rstest]
fn test_vibration_fixture_is_non_zero(preprocessed_frames: Vec<CvlMat>) {
    let abs_frame =
        gen_abs_frame_reduce(&preprocessed_frames).expect("failed to generate abs frame");
    let mut dst = CvlMat::default();
    compute_vibration(&abs_frame, &mut dst, 8, 2, &ColorBounds::default())
        .expect("failed to compute vibration");
    let stat = dst.statistic().expect("vibration statistic is missing");
    assert!(stat.ch1 + stat.ch2 + stat.ch3 + stat.ch4 > 0);
}

#[rstest]
#[case(vec![])]
#[case(vec![Statistic::new(5, 6, 7, 8)])]
fn test_compute_statistic_short_history_is_zero(#[case] stats: Vec<Statistic>) {
    let dispersion = compute_statistic(&stats, 10.0);
    assert_eq!(
        (
            dispersion.ch1,
            dispersion.ch2,
            dispersion.ch3,
            dispersion.ch4
        ),
        (0.0, 0.0, 0.0, 0.0)
    );
}

#[rstest]
fn test_compute_statistic_normalization_scales() {
    let stats = [
        Statistic::new(100, 200, 300, 400),
        Statistic::new(110, 230, 280, 460),
    ];
    let half = compute_statistic(&stats, 20.0);
    let full = compute_statistic(&stats, 10.0);
    assert!((full.ch1 - 2.0 * half.ch1).abs() < 1e-4);
}

#[rstest]
fn test_cvlmat_to_f64_vec_empty_is_error() {
    assert!(CvlMat::default().to_f64_vec().is_err());
}

#[rstest]
fn test_cvlmat_try_clone() {
    let mut source = gray_mat(2, 2, 5.0);
    source.set_statistic(Statistic::new(1, 2, 3, 4));
    let cloned = source.try_clone().expect("failed to clone CvlMat");
    assert_eq!((cloned.rows(), cloned.columns()), (2, 2));
    assert_eq!(
        cloned.statistic().expect("cloned statistic is missing").ch3,
        3
    );
}

#[rstest]
fn test_cvlmat_try_new_with_data_copies() {
    let mat = {
        let bytes = vec![1u8, 2, 3, 4];
        CvlMat::try_new_with_data(2, 2, opencv::core::CV_8UC1, &bytes)
            .expect("failed to create Mat from bytes")
    };
    assert_eq!(
        mat.to_f64_vec().expect("failed to convert Mat to f64 vec"),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[rstest]
fn test_cvlmat_try_new_with_data_wrong_len_is_error() {
    let bytes = vec![1u8, 2, 3];
    assert!(CvlMat::try_new_with_data(2, 2, opencv::core::CV_8UC1, &bytes).is_err());
}

#[rstest]
fn test_dispersion_try_from() {
    let dispersion = Dispersion::try_from(vec![1.0, 2.0, 3.0, 4.0])
        .expect("failed to build Dispersion from four channels");
    assert_eq!((dispersion.ch1, dispersion.ch4), (1.0, 4.0));
    assert!(matches!(
        Dispersion::try_from(vec![1.0, 2.0, 3.0]),
        Err(ProcessingError::InvalidDispersion)
    ));
}

#[rstest]
fn test_resize_frame() {
    let src = gray_mat(4, 4, 100.0);
    let mut dst = CvlMat::default();
    gen_resized_frame(&src, &mut dst, 2, 2, opencv::imgproc::INTER_AREA)
        .expect("failed to resize frame");
    assert_eq!((dst.rows(), dst.columns()), (2, 2));
    assert_eq!(calculate_mat_median(&dst), Some(100.0));
}

#[rstest]
fn test_vibration_clears_reused_buffer() {
    let active = CvlMat::new(
        opencv::core::Mat::new_rows_cols_with_default(
            5,
            5,
            opencv::core::CV_8UC1,
            opencv::core::Scalar::all(255.0),
        )
        .expect("failed to create an active Mat"),
    );
    let mut dst = CvlMat::default();
    compute_vibration(&active, &mut dst, 1, 1, &ColorBounds::new(1, 1, 1, 1))
        .expect("failed to compute vibration on active frame");
    assert!(dst.statistic().expect("active statistic is missing").ch4 > 0);

    compute_vibration(
        &gray_mat(5, 5, 0.0),
        &mut dst,
        1,
        1,
        &ColorBounds::default(),
    )
    .expect("failed to compute vibration on zero frame");
    let sums = opencv::core::sum_elems(dst.frame()).expect("failed to sum vibration frame");
    assert!(sums.0.iter().all(|value| *value == 0.0));
    let stat = dst.statistic().expect("vibration statistic is missing");
    assert_eq!((stat.ch1, stat.ch2, stat.ch3, stat.ch4), (0, 0, 0, 0));
}
