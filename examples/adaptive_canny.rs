use cvlcore::analysis::{canny_with_threshold, CannyOptions, CannyThreshold};
use cvlcore::core::{gen_grayscale_frame, CvlMat};
use cvlcore::ui::{Color, MainWindow, Point, WindowSignals};
use cvlcore::{CaptureStream, StreamResult, StreamSource};

const USAGE_INFO: &str = "Usage: adaptive_canny <video> [median|otsu|adaptive|manual]";

fn main() -> StreamResult<()> {
    let mut args = std::env::args();

    let _ = args.next();
    let file_path = args.next().expect(USAGE_INFO);

    let mode = args.next().unwrap_or_else(|| "otsu".to_string());
    let options = options_for(&mode);

    let window_name = "CVLCore adaptive canny (file)";
    let window = MainWindow::new(window_name);
    window.create_window()?;

    let mut vcap = CaptureStream::default();
    vcap.open_stream(file_path.as_str(), StreamSource::VideoFile)?;
    processing_stream(&mut vcap, &window, &mode, &options)?;

    window.close_window()?;
    Ok(())
}

fn options_for(mode: &str) -> CannyOptions {
    let threshold = match mode {
        "median" => CannyThreshold::MedianSigma { sigma: 0.05 },
        "adaptive" => CannyThreshold::Adaptive {
            block_size: 5,
            c: 2.0,
        },
        "manual" => CannyThreshold::Manual {
            low: 50.0,
            high: 150.0,
        },
        _ => CannyThreshold::Otsu { low_ratio: 0.5 },
    };

    CannyOptions {
        threshold,
        ..Default::default()
    }
}

fn processing_stream(
    vcap: &mut CaptureStream,
    window: &MainWindow,
    mode: &str,
    options: &CannyOptions,
) -> StreamResult<()> {
    let mut frame_index = 0usize;

    while let Ok(frame) = vcap.read_frame() {
        let mut gray = CvlMat::default();
        if let Err(err) = gen_grayscale_frame(&frame, &mut gray) {
            println!("grayscale error: {err:?}");
            continue;
        }

        let mut edges = CvlMat::default();
        match canny_with_threshold(&gray, &mut edges, options) {
            Ok(diagnostics) => {
                if frame_index.is_multiple_of(30) {
                    let text = format!(
                        "mode={} frame={} low={:.2} high={:.2} otsu={:?} adaptive_mask={}",
                        mode,
                        frame_index,
                        diagnostics.low,
                        diagnostics.high,
                        diagnostics.otsu_threshold,
                        diagnostics.adaptive_mask_used,
                    );

                    let _ = window.put_text(
                        &mut edges,
                        &text,
                        Point::new(10, 30),
                        0.6,
                        Color::GREEN,
                        2,
                    );
                }
                window.show_frame(&edges)?;
            }
            Err(err) => println!("canny error: {err:?}"),
        }

        frame_index += 1;

        match window.wait_event()? {
            WindowSignals::KeepProcessing => {}
            WindowSignals::CLoseApplication => break,
        }
    }

    Ok(())
}
