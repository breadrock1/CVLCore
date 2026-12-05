mod common;
use common::load_resource_frames;

use cvlcore::{ChainStage, CvlMat};
use cvlcore::native::Dispersion;
use opencv::core::MatTraitConst;

use crate::common::load_and_preprocess_frames;

#[test]
fn test_chain_processing() {
    let abs_frames = load_and_preprocess_frames();
    let src_frame = abs_frames.first().cloned().expect("no frame found");

    let mut chain_stage = ChainStage::default();
    chain_stage.set_frames(abs_frames);
    let mut processing_result = chain_stage
        .with_frame(src_frame)
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration();

    let chain_result = processing_result.get_result().expect("failed to get result");
    assert_eq!(chain_result.frame().channels(), 4);
    assert_eq!(chain_result.frame().dims(), 2);
}

#[test]
fn test_chain_statistic() {
    let frames = load_resource_frames();
    let all_frames = frames.into_iter().map(CvlMat::new).collect::<Vec<CvlMat>>();

    let mut dispertion = Dispersion::default();
    let mut chain_stage = ChainStage::default();
    for cvlmat in all_frames {
        let precessing_result = chain_stage
            .with_frame(cvlmat)
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();

        match precessing_result.dispersion() {
            None => continue,
            Some(result) => dispertion = result.clone(),
        }
    }

    assert_eq!(dispertion.ch1, 177.78374);
    assert_eq!(dispertion.ch2, 78.44896);
    assert_eq!(dispertion.ch3, 198.52461);
    assert_eq!(dispertion.ch4, 141.05609);
}
