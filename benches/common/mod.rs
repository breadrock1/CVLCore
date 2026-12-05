use std::path::Path;
use opencv::core::Mat;
use opencv::imgcodecs::imread;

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
