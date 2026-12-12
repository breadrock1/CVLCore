use cvlcore::ui::{MainWindow, WindowSignals};
use cvlcore::{
    Capture, CaptureStream, ChainStage, CvlMat, ProcessingError, ProcessingSettings, Roi,
};
use cvlcore::{StreamResult, StreamSource};

fn main() -> StreamResult<()> {
    let args: Vec<String> = std::env::args().collect();
    let file_path = args
        .get(1)
        .expect("Usage: roi_example <video> [x y width height]");

    let window_name = "CVLCore ROI";
    let window = MainWindow::new(window_name);
    window.create_window()?;

    let mut vcap = CaptureStream::default();
    vcap.open_stream(file_path.as_str(), StreamSource::VideoFile)?;

    let first_frame = vcap.read_frame()?;
    let roi = parse_roi(&args, first_frame.rows(), first_frame.columns());
    println!(
        "ROI: x={} y={} w={} h={}",
        roi.x, roi.y, roi.width, roi.height
    );

    let settings = ProcessingSettings {
        roi: Some(roi),
        ..Default::default()
    };
    let mut chain = ChainStage::default();
    chain.with_settings(settings);

    let mut keep_processing = process_frame(&mut chain, first_frame, &window)?;
    while keep_processing {
        match vcap.read_frame() {
            Ok(frame) => keep_processing = process_frame(&mut chain, frame, &window)?,
            Err(_) => break,
        }
    }

    window.close_window()?;
    Ok(())
}

fn parse_roi(args: &[String], rows: i32, cols: i32) -> Roi {
    if let (Some(x), Some(y), Some(width), Some(height)) = (
        args.get(2).and_then(|value| value.parse().ok()),
        args.get(3).and_then(|value| value.parse().ok()),
        args.get(4).and_then(|value| value.parse().ok()),
        args.get(5).and_then(|value| value.parse().ok()),
    ) {
        let roi = Roi::new(x, y, width, height);
        assert!(roi.is_valid_for(rows, cols), "ROI is outside the frame");
        roi
    } else {
        Roi::new(cols / 4, rows / 4, cols / 2, rows / 2)
    }
}

fn process_frame(
    chain: &mut ChainStage<Capture>,
    frame: CvlMat,
    window: &MainWindow,
) -> StreamResult<bool> {
    let processing = chain
        .with_frame(frame)
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();

    if let Some(dispersion) = processing.dispersion() {
        println!("dispersion: {:?}", dispersion);
    }

    match processing.get_result() {
        Ok(mat) => window.show_frame(mat)?,
        Err(ProcessingError::NotEnoughFrames) => {}
        Err(err) => println!("processing error: {err:?}"),
    }

    Ok(matches!(
        window.wait_event()?,
        WindowSignals::KeepProcessing
    ))
}
