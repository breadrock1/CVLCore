use cvlcore::ui::{MainWindow, WindowSignals};
use cvlcore::ChainStage;
use cvlcore::StreamResult;
use cvlcore::{CaptureStream, StreamSource};

fn main() -> StreamResult<()> {
    let url_address = std::env::args()
        .next_back()
        .expect("RTSP address has not been passed!");

    let window_name = "CVLCore vibration detection (rtsp)";
    let window = MainWindow::new(window_name);
    window.create_window()?;

    let mut vcap = CaptureStream::default();
    vcap.open_stream(url_address.as_str(), StreamSource::RtspStream)?;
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
