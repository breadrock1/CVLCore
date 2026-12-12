use cvlcore::ui::{MainWindow, WindowSignals};
use cvlcore::ChainStage;
use cvlcore::StreamResult;
use cvlcore::{CaptureStream, StreamSource};

fn main() -> StreamResult<()> {
    let file_path_arg = std::env::args()
        .next_back()
        .expect("Video file path has not been passed!");

    let window_name = "CVLCore vibration statistic (file)";
    let window = MainWindow::new(window_name);
    window.create_window()?;

    let mut vcap = CaptureStream::default();
    vcap.open_stream(file_path_arg.as_str(), StreamSource::VideoFile)?;
    processing_stream(&mut vcap, &window)?;

    window.close_window()?;
    Ok(())
}

fn processing_stream(vcap: &mut CaptureStream, window: &MainWindow) -> StreamResult<()> {
    let mut chain_stage = ChainStage::default();

    while let Ok(frame) = vcap.read_frame() {
        let processing_result = chain_stage
            .with_frame(frame)
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();

        if let Some(dispersion) = processing_result.dispersion() {
            println!("dispersion: {:?}", dispersion);
        }

        let cvl_mat = match processing_result.get_result() {
            Ok(mat) => mat,
            Err(err) => {
                println!("processing error: {:#?}", err);
                continue;
            }
        };

        window.show_frame(cvl_mat)?;
        match window.wait_event()? {
            WindowSignals::KeepProcessing => {}
            WindowSignals::CLoseApplication => break,
        }
    }

    Ok(())
}
