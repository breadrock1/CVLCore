use cvlcore::native::CvlMat;
use cvlcore::native::{gen_canny_frame_by_sigma, gen_grayscale_frame};
use opencv::core::Mat;
use opencv::imgcodecs::imread;
use std::path::Path;

pub fn load_resource_frames() -> Vec<Mat> {
    let flags = 3;

    Path::new("tests/resources/")
        .read_dir()
        .expect("failed to read dir")
        .map(Result::unwrap)
        .filter(|f| f.file_name().to_str().unwrap().contains("test_file_"))
        .map(|f| f.path().to_str().unwrap().to_string())
        .map(|f| imread(f.as_str(), flags).unwrap())
        .collect()
}

pub fn load_and_preprocess_frames() -> Vec<CvlMat> {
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
            gen_canny_frame_by_sigma(&m, &mut canny_cvl, 3, 0.05, true).expect("failed to generate canny");
            canny_cvl
        })
        // .map(Rc::new)
        .collect::<Vec<CvlMat>>()
}