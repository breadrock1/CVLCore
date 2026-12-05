#![cfg(not(doctest))]

mod deque;
pub use deque::CvlMatDeque;

mod bound;
pub use bound::ColorBounds;
pub use bound::{BLACK_COLOR, CYAN_COLOR, GREEN_COLOR, RED_COLOR, YELLOW_COLOR};

mod cvl_mat;
pub use cvl_mat::CvlMat;

mod statistic;
pub use statistic::{Dispersion, Statistic};

mod error;
pub use error::{ProcessingError, ProcessingResult};

use ndarray::{Array, Array1};
use opencv::boxed_ref::BoxedRef;
use opencv::core::{absdiff, cart_to_polar, count_non_zero, find_non_zero, AlgorithmHint};
use opencv::core::{Mat, MatExprTraitConst, MatTrait, MatTraitConst, MatTraitConstManual};
use opencv::core::{Point, Rect, Scalar, Vector};
use opencv::core::{BORDER_DEFAULT, CV_32F, CV_64FC4, CV_8UC3};
use opencv::imgproc::{canny, cvt_color, sobel, threshold};
use opencv::imgproc::{COLOR_BGR2GRAY, THRESH_BINARY};

const CHANNELS_COUNT: usize = 4;
const MAT_MEDIAN_NORMAL: f64 = 1.0;
pub const BGR_CV_IMAGE: i32 = 16;
pub const ANY_2_DIM_IMAGE: i32 = 0;

/// Transformations within RGB space like adding/removing the alpha channel, reversing the
/// channel order, conversion to/from 16-bit RGB color (R5:G6:B5 or R5:G5:B5), as well as
/// conversion to/from grayscale.
///
/// ![grayscale](/resources/grayscale.jpg "Example of Grayscale image")
///
/// ## Parameters:
/// * frame: (&CvlMat) the passed video stream frame to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenGrayScale`](ProcessingError::GenGrayScale) if failed while trying to
/// transform passed image to grayscale image.
#[inline(always)]
pub fn gen_grayscale_frame(frame: &CvlMat, dst: &mut CvlMat) -> ProcessingResult {
    let result = cvt_color(
        frame.frame(),
        dst.frame_mut(),
        COLOR_BGR2GRAY,
        1,
        AlgorithmHint::ALGO_HINT_DEFAULT,
    );

    result.map_err(ProcessingError::GenGrayScale)
}

/// This method returns threshold image from passed bgr-image by passed black/white bounds
/// values. The simplest thresholding methods replace each pixel in an image with a black
/// pixel if the image intensity less than a fixed value called the threshold if the pixel
/// intensity is greater than that threshold. This function is necessary for further image
/// transformation to generate pixels vibration image.
///
/// ## Parameters
/// * frame: (&CvlMat) the passed video stream frame to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
/// * tresh: (f64) the black bound-value to swap pixel value to 1.
/// * maxval: (f64) the white bound-value to swap pixel value to 0.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenThreshold`](ProcessingError::GenThreshold) if failed while trying to
/// transform passed image to threshold image.
#[inline(always)]
pub fn gen_threshold_frame(
    frame: &CvlMat,
    dst: &mut CvlMat,
    thresh: f64,
    maxval: f64,
) -> ProcessingResult {
    let result = threshold(
        frame.frame(),
        dst.frame_mut(),
        thresh,
        maxval,
        THRESH_BINARY,
    );
    result.map(|_| {}).map_err(ProcessingError::GenThreshold)
}

/// This method returns canny image from passed grayscale image by passed parameters.
/// The Canny edge detector is an edge detection operator that uses a multi-stage algorithm
/// to detect a wide range of edges in images. It was developed by John F. Canny in 1986.
/// Canny also produced a computational theory of edge detection explaining why the
/// technique works.
///
/// ![canny](/resources/canny.jpg "Example of Canny image")
///
/// ## Parameters:
/// * frame: (&CvlMat) the passed video stream frame to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
/// * low: (f64) the first threshold for the hysteresis procedure.
/// * high: (f64) the second threshold for the hysteresis procedure.
/// * size: (i32) the aperture size of Sobel operator to generate Canny view.
/// * is_l2: (bool) the specifies the equation for finding gradient magnitude.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenCanny`](ProcessingError::GenCanny) if failed while trying to
/// transform passed image to canny image.
#[inline(always)]
pub fn gen_canny_frame(
    frame: &CvlMat,
    dst: &mut CvlMat,
    low: f64,
    high: f64,
    size: i32,
    is_l2: bool,
) -> ProcessingResult {
    let result = canny(frame.frame(), dst.frame_mut(), low, high, size, is_l2);
    result.map_err(ProcessingError::GenCanny)
}

/// This method returns canny image from passed grayscale image by passed parameters.
/// The Canny edge detector is an edge detection operator that uses a multi-stage algorithm
/// to detect a wide range of edges in images. It was developed by John F. Canny in 1986.
/// Canny also produced a computational theory of edge detection explaining why the
/// technique works.
///
/// ![canny](/resources/canny.jpg "Example of Canny image")
///
/// ## Parameters:
/// * frame: (&CvlMat) the passed video stream frame to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
/// * size: (i32) the aperture size of Sobel operator to generate Canny view.
/// * sigma: (f64) the value to vary the percentage thresholds that are determined based on simple statistics.
/// * is_l2: (bool) the specifies the equation for finding gradient magnitude.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenCanny`](ProcessingError::GenCanny) if failed while trying to
/// transform passed image to canny image.
#[inline(always)]
pub fn gen_canny_frame_by_sigma(
    frame: &CvlMat,
    dst: &mut CvlMat,
    size: i32,
    sigma: f64,
    is_l2: bool,
) -> ProcessingResult {
    let median = calculate_mat_median(frame).unwrap_or(0f64);
    let (low, high) = (
        MAT_MEDIAN_NORMAL - sigma + median,
        MAT_MEDIAN_NORMAL + sigma + median,
    );
    gen_canny_frame(frame, dst, low, high, size, is_l2)
}

/// This method returns arithmetic mean (average) of all elements in array.
/// In mathematics and statistics, the arithmetic mean / arithmetic average is the sum of a
/// collection of numbers divided by the count of numbers in the collection. The collection
/// is often a set of results from an experiment, an observational study, or a survey. The
/// term "arithmetic mean" is preferred in some mathematics and statistics contexts because
/// it helps distinguish it from other types of means, such as geometric and harmonic.
///
/// ## Parameters:
/// * frame: (&CvlMat) a passed video stream frame to transform.
///
/// ## Results:
/// Returns `Option<f64>` of executing [`Array::mean`] method from ndarray library.
pub fn calculate_mat_median(frame: &CvlMat) -> Option<f64> {
    let mat_frame = frame.frame();
    let rows = mat_frame.rows() as usize;
    let cols = mat_frame.cols() as usize;

    let Ok(data) = frame.frame().data_typed::<u8>() else {
        return None;
    };

    let buffer = data.iter().map(|d| *d as f64).collect();

    Array::from_shape_vec((rows, cols), buffer)
        .unwrap_or_default()
        .mean()
}

/// This method returns distribution image from passed grayscale image by passed parameters.
/// The distribution image is representation of the distribution of pixel gradients intensities
/// in a digital image. As I mentioned in the introduction, image gradients are used as the
/// basic building blocks in many computer vision and image processing applications. However,
/// the network application of image gradients lies within edge detection.
///
/// ## Parameters:
/// * cvl_mat: (&CvlMat) a passed video stream frame to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
/// * thresh: (f64) a black/white bound-value to thresholding source image.
/// * maxval: (f64) a maximum value to use with the thresholding types.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenDistribution`](ProcessingError::GenDistribution) if failed while trying to
/// transform passed image to distribution image.
pub fn gen_distribution_frame(
    cvl_mat: &CvlMat,
    dst: &mut CvlMat,
    thresh: f64,
    maxval: f64,
) -> ProcessingResult {
    let mat_frame = cvl_mat.frame();
    gen_sobel_frame(mat_frame, dst)?;
    let g_x = dst.frame();
    let g_y = dst.frame();

    let mut magnitude = Mat::default();
    let mut orientation = Mat::default();
    cart_to_polar(&g_x, &g_y, &mut magnitude, &mut orientation, true)
        .map_err(ProcessingError::GenDistribution)?;

    let mut mask = Mat::default();
    threshold(&magnitude, &mut mask, thresh, maxval, THRESH_BINARY)
        .map_err(ProcessingError::GenDistribution)?;

    let scalar = Scalar::new(0.0, 0.0, 0.0, 0.0);
    let shape = (orientation.rows(), orientation.cols(), 3);
    let img_map = Mat::new_rows_cols_with_default(shape.0, shape.1, CV_8UC3, scalar)
        .map_err(ProcessingError::GenDistribution)?;

    dst.set_frame(img_map);

    // let mut nonzero_mask = VectorOfMat::default();
    // println!("{} {}", mat_frame.channels(), mat_frame.dims());
    // find_non_zero(&mat_frame, &mut nonzero_mask).unwrap();

    // let non_zero_count = count_non_zero(&orientation).unwrap();
    // let colored_scalar = match non_zero_count {
    //     val if val < neighbours => Scalar::from(BLACK_COLOR),
    //     val if val >= color_borders.get(4) => Scalar::from(RED_COLOR),
    //     val if val >= color_borders.get(3) => Scalar::from(YELLOW_COLOR),
    //     val if val >= color_borders.get(2) => Scalar::from(CYAN_COLOR),
    //     val if val >= color_borders.get(1) => Scalar::from(GREEN_COLOR),
    //     _ => Scalar::from(BLACK_COLOR),
    // };

    Ok(())
}

/// Calculates the first, second, third, or mixed image derivatives using an extended Sobel operator.
/// The Sobel operators combine Gaussian smoothing and differentiation, so the result is more or less
/// resistant to the noise. Most often, the function is called with ( xorder = 1, yorder = 0, ksize = 3)
/// or ( xorder = 0, yorder = 1, ksize = 3) to calculate the first x- or y- image derivative.
/// The first case corresponds to a kernel of:
///
/// ## Parameters:
/// * frame: (&Mat) the passed video stream frame to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
///
/// ## Returns:
/// Returns `Ok(()))` of executing [`sobel`] method of opencv library.
///
/// ## Errors:
/// Returns [`GenSobel`](ProcessingError::GenSobel) if failed while trying to
/// transform passed image to distribution image.
#[inline(always)]
fn gen_sobel_frame(frame: &Mat, dst: &mut CvlMat) -> ProcessingResult {
    let result = sobel(
        frame,
        dst.frame_mut(),
        CV_32F,
        1,
        0,
        3,
        1.0,
        0f64,
        BORDER_DEFAULT,
    );
    result.map_err(ProcessingError::GenSobel)
}

/// There is wrapper method to invoke opencv::absdiff() method.
///
/// ## Parameters:
/// * img1: (&Mat) a first passed frame;
/// * img2: (&Mat) a second passed frame to sub;
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenDifferences`](ProcessingError::GenDifferences) if failed while trying to
/// execute [`absdiff`] method for passed images.
#[inline]
fn gen_diff_frame(img1: &Mat, img2: &Mat, dst: &mut CvlMat) -> ProcessingResult {
    let result = absdiff(img1, img2, dst.frame_mut());
    result.map_err(ProcessingError::GenDifferences)
}

/// This recursive method returns result-image of opencv::absdiff() method by passed
/// list of followed one by one frames of video stream. A result-image presents matrix
/// Absolute difference between two 2D-arrays when they have the same size and type
/// which used for removing from further analysis static pixels.
///
/// ![difference](/resources/difference.jpg "Example of Difference image")
///
/// For example, we have both matrix:
///
///     0 1 0       0 1 0      0 0 0
///     1 0 1  and  1 1 1  =>  0 1 0
///     0 1 0       0 1 0      0 0 0
///
/// ## Parameters:
/// * frame_images: (&[`Rc<CvlMat>`]) a list of video stream frames to get difference-image;
///
/// ## Returns:
/// Returns `Ok(CvlMat)` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenAbs`](ProcessingError::GenAbs) if failed while trying to generate difference
/// image from passed set of canny images.
// pub fn gen_abs_frame(frame_images: &[Rc<CvlMat>]) -> Result<CvlMat, ProcessingError> {
pub fn gen_abs_frame(frame_images: &[CvlMat]) -> Result<CvlMat, ProcessingError> {
    if frame_images.is_empty() {
        return Err(ProcessingError::DequeEmpty);
    }

    if frame_images.len() == 1 {
        let frame = frame_images.first().ok_or(ProcessingError::GenAbs)?;
        // let own_frame = frame.as_ref().to_owned();
        let own_frame = frame.to_owned();
        return Ok(own_frame);
    }

    let base_image = frame_images.last().unwrap();
    let sliced_array = &frame_images[0..frame_images.len() - 1];
    // let differences: Vec<Rc<CvlMat>> = sliced_array
    let differences: Vec<CvlMat> = sliced_array
        .iter()
        .map(|m| {
            let mut dst = CvlMat::default();
            gen_diff_frame(base_image.frame(), m.frame(), &mut dst)?;
            Ok(dst)
        })
        .collect::<Result<Vec<CvlMat>, ProcessingError>>()?;

    let result_image = gen_abs_frame(&differences)?;
    Ok(result_image)
}

/// This method returns reduced result-image of opencv::absdiff() method by passed
/// list of followed one by one frames of video stream. A result-image presents matrix
/// Absolute difference between two 2D-arrays when they have the same size and type
/// which used for removing from further analysis static pixels.
///
/// ![difference](/resources/difference.jpg "Example of Difference image")
///
/// For example, we have both matrix:
///
///     0 1 0       0 1 0      0 0 0
///     1 0 1  and  1 1 1  =>  0 1 0
///     0 1 0       0 1 0      0 0 0
///
/// ## Parameters:
/// * frame_images: (&[`Rc<CvlMat>`]) a list of video stream frames to get difference-image;
///
/// ## Returns:
/// Returns `Ok(CvlMat)` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`GenAbs`](ProcessingError::GenAbs) if failed while trying to generate difference
/// image from passed set of canny images.
// pub fn gen_abs_frame_reduce(frame_images: &[Rc<CvlMat>]) -> Result<CvlMat, ProcessingError> {
pub fn gen_abs_frame_reduce(frame_images: &[CvlMat]) -> Result<CvlMat, ProcessingError> {
    let mut iter = frame_images.iter();
    let Some(first) = iter.next() else {
        return Err(ProcessingError::GenAbs);
    };

    let mut accumulator = first.clone();
    for next in iter {
        let mut dst = CvlMat::default();
        gen_diff_frame(accumulator.frame(), next.frame(), &mut dst)?;
        accumulator = dst;
    }

    Ok(accumulator)
}

/// This method returns image with vibrating pixels (colored by bounds values) by passed image.
/// The main algorithm iterates over each pixel of Canny-image and calculate amount of nonzero
/// pixels around current pixel. A target computed value replaced instead pixel value.
/// The vibration image is network procedure which used for anxiety triggering by dispersion
/// of statistic values.
///
/// ![vibration](/resources/vibration.jpg "Example of Vibration image")
///
/// ## Parameters:
/// * image: (&CvlMat) a passed diff-image (results of abs) to transform.
/// * dst: (&mut CvlMat) the passed video stream frame to store transformed frame.
/// * neighbours: (i32) a neighbours count value to filter noise of vibration.
/// * window_size: (i32) a offset from central pixel to compute non-null pixel neighbours.
/// * color_bounds: (&ColorBounds) a object with channels values to set color for pixels.
///
/// ## Returns:
/// Returns `Ok(()))` on success, otherwise returns an error.
///
/// ## Errors:
/// Returns [`ComputeVibration`](ProcessingError::ComputeVibration) if failed while trying to
/// transform difference image to vibration image.
pub fn compute_vibration(
    image: &CvlMat,
    dst: &mut CvlMat,
    neighbours: i32,
    window_size: i32,
    color_bounds: &ColorBounds,
) -> ProcessingResult {
    let frame_mat = image.frame();
    let mut computed_statistic = Statistic::default();
    let mut result_frame = create_zeros_mat(frame_mat.rows(), frame_mat.cols(), CV_64FC4)?;

    let mut non_zero_pixels = Vector::<Point>::new();
    find_non_zero(frame_mat, &mut non_zero_pixels).map_err(ProcessingError::ComputeVibration)?;

    for non_zero_point in non_zero_pixels {
        let (row, col) = (non_zero_point.y, non_zero_point.x);
        if row == 0 || col == 0 {
            continue;
        }

        let Ok(roi_matrix) = create_roi_mat(frame_mat, row, col, window_size) else {
            continue;
        };

        let non_zero_count = match count_non_zero(&roi_matrix) {
            Ok(count) if count < neighbours => continue,
            Ok(count) => count,
            Err(_) => continue,
        };

        let colored_scalar = match non_zero_count {
            val if val >= color_bounds.get(4) => {
                computed_statistic.ch4 += 1;
                Scalar::from(RED_COLOR)
            }
            val if val >= color_bounds.get(3) => {
                computed_statistic.ch3 += 1;
                Scalar::from(YELLOW_COLOR)
            }
            val if val >= color_bounds.get(2) => {
                computed_statistic.ch2 += 1;
                Scalar::from(CYAN_COLOR)
            }
            val if val >= color_bounds.get(1) => {
                computed_statistic.ch1 += 1;
                Scalar::from(GREEN_COLOR)
            }
            _ => Scalar::from(BLACK_COLOR),
        };

        result_frame
            .at_2d_mut::<Scalar>(row, col)
            .unwrap()
            .copy_from_slice(colored_scalar.as_slice());
    }

    dst.set_frame(result_frame);
    dst.set_statistic(computed_statistic);

    Ok(())
}

/// This method returns new Mat object with zeros by passed rows, columns and type parameters.
/// There is wrapper for [Mat::zeros] method.
///
/// ## Parameters:
/// * rows: (i32) a rows of Mat.
/// * cols: (i32) a columns of Mat.
/// * cv_type: (i32) a Mat type (like CV_64FC4).
///
/// ## Returns:
/// Returns `Option<Mat>` of executing [`Mat::zeros`] method from opencv library.
#[inline(always)]
fn create_zeros_mat(rows: i32, cols: i32, cv_type: i32) -> Result<Mat, ProcessingError> {
    let zeros_frame = Mat::zeros(rows, cols, cv_type).map_err(ProcessingError::ComputeVibration)?;

    zeros_frame
        .to_mat()
        .map_err(ProcessingError::ComputeVibration)
}

/// There is wrapper for [Mat::roi] method which returns a sub-Mat object from source Mat and Rect.
/// By window parameter we get a sub-Mat with center point of (row, column).
///
/// ## Parameters:
/// * frame: (&Mat) a Mat to roi.
/// * rows: (i32) a rows of Mat point.
/// * cols: (i32) a columns of Mat point.
/// * window: (i32) an offset size.
///
/// ## Returns:
/// Returns `Option<Mat>` of executing [`Mat::roi`] method from opencv library.
#[inline(always)]
fn create_roi_mat(
    frame: &Mat,
    row: i32,
    col: i32,
    window: i32,
) -> Result<BoxedRef<'_, Mat>, ProcessingError> {
    let l_corn = Point::new(col - window, row - window);
    let r_corn = Point::new(col + window, row + window);
    let rect = Rect::from_points(l_corn, r_corn);
    Mat::roi(frame, rect).map_err(ProcessingError::ComputeVibration)
}

pub fn compute_statistic(history_stats: Vec<&Statistic>, normalization: f32) -> Dispersion {
    let stats_arrays: Vec<Array1<u16>> = history_stats
        .into_iter()
        .map(|st| {
            Array1::from_shape_vec(CHANNELS_COUNT, vec![st.ch1, st.ch2, st.ch3, st.ch4]).unwrap()
        })
        .collect();

    if stats_arrays.is_empty() {
        return Dispersion::default();
    }

    let mut channel_means = [0f64; CHANNELS_COUNT];
    for array in &stats_arrays {
        for (index, value) in array.iter().enumerate() {
            channel_means[index] += *value as f64;
        }
    }
    for mean in channel_means.iter_mut() {
        *mean /= stats_arrays.len() as f64;
    }

    let mut squared_deviations = [0f32; CHANNELS_COUNT];
    for array in &stats_arrays {
        for (index, value) in array.iter().enumerate() {
            let deviation = *value as f64 - channel_means[index];
            squared_deviations[index] += (deviation * deviation) as f32;
        }
    }

    Dispersion::from(
        squared_deviations
            .into_iter()
            .map(f32::sqrt)
            .map(|val| val / normalization)
            .collect::<Vec<f32>>(),
    )
}

#[cfg(test)]
mod tests;
