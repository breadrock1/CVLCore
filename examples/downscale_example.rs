use std::time::Instant;

use cvlcore::ui::{MainWindow, WindowSignals};
use cvlcore::{
    CaptureStream, ChainStage, ProcessingError, ProcessingSettings, StreamResult, StreamSource,
};

fn main() -> StreamResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let file_path = args
        .get(1)
        .expect("Usage: downscale_example <video> [factor]");
    let factor = args
        .get(2)
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.5);

    let window_name = "CVLCore Downscale";
    let window = MainWindow::new(window_name);
    window.create_window();

    let mut vcap = CaptureStream::default();
    vcap.open_stream(file_path.as_str(), StreamSource::VideoFile)?;

    let settings = ProcessingSettings {
        downscale: Some(factor),
        ..Default::default()
    };
    println!("downscale factor: {factor}");
    processing_stream(&mut vcap, &window, settings);

    window.close_window();
    Ok(())
}

fn processing_stream(vcap: &mut CaptureStream, window: &MainWindow, settings: ProcessingSettings) {
    let mut chain = ChainStage::default();
    chain.with_settings(settings);
    let mut frame_index = 0usize;
    let mut total_time = 0.0f64;
    let mut measured_frames = 0usize;

    while let Ok(frame) = vcap.read_frame() {
        let started = Instant::now();
        let processing = chain
            .with_frame(frame)
            .process()
            .grayscale()
            .canny()
            .reduce_abs()
            .vibration()
            .statistic();
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

        match processing.get_result() {
            Ok(mat) => {
                total_time += elapsed_ms;
                measured_frames += 1;
                if frame_index.is_multiple_of(30) {
                    let average = total_time / measured_frames as f64;
                    println!(
                        "frame={frame_index} avg={average:.2}ms out={}x{}",
                        mat.columns(),
                        mat.rows()
                    );
                }
                window.show_frame(mat);
            }
            Err(ProcessingError::NotEnoughFrames) => {}
            Err(err) => println!("processing error: {err:?}"),
        }

        frame_index += 1;

        match window.wait_event() {
            WindowSignals::KeepProcessing => {}
            WindowSignals::CLoseApplication => break,
        }
    }

    if measured_frames > 0 {
        println!(
            "average processing time: {:.2}ms over {} frames",
            total_time / measured_frames as f64,
            measured_frames
        );
    }
}
