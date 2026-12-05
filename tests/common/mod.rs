use opencv::core::Mat;
use opencv::imgcodecs::imread;
use std::path::Path;

fn file_index(path: &Path) -> u32 {
    path.file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.rsplit('_').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

pub fn load_resource_frames() -> Vec<Mat> {
    let flags = 3;
    let mut paths: Vec<_> = Path::new("tests/resources/")
        .read_dir()
        .expect("failed to read dir")
        .map(Result::unwrap)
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
        .map(|p| imread(p.to_str().unwrap(), flags).unwrap())
        .collect()
}
