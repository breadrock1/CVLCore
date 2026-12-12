use cvlcore::analysis::{Motion, MotionAnalyzer, MotionSettings};
use cvlcore::core::{gen_grayscale_frame, CvlMat};
use cvlcore::ui::{Color, MainWindow, Point, WindowSignals};
use cvlcore::{CaptureStream, StreamResult, StreamSource};

fn main() -> StreamResult<()> {
    let file_path = std::env::args()
        .nth(1)
        .expect("Usage: optical_flow <video>");

    let window_name = "CVLCore Optical Flow";
    let window = MainWindow::new(window_name);
    window.create_window()?;

    let mut vcap = CaptureStream::default();
    vcap.open_stream(file_path.as_str(), StreamSource::VideoFile)?;

    let mut motion =
        MotionAnalyzer::new(MotionSettings::default()).expect("failed to create MotionAnalyzer");

    processing_stream(&mut vcap, &window, &mut motion)?;

    window.close_window()?;
    Ok(())
}

fn processing_stream(
    vcap: &mut CaptureStream,
    window: &MainWindow,
    motion: &mut MotionAnalyzer,
) -> StreamResult<()> {
    let mut frame_index = 0usize;

    while let Ok(mut frame) = vcap.read_frame() {
        let mut gray = CvlMat::default();
        if let Err(err) = gen_grayscale_frame(&frame, &mut gray) {
            println!("grayscale error: {err:?}");
            continue;
        }

        let text = match motion.update(&gray) {
            Ok(Some(motion)) => {
                if frame_index.is_multiple_of(15) {
                    println!(
                        "frame={frame_index} dx={:.2} dy={:.2} speed={:.2}px/frame angle={:.1}deg valid={:.2}",
                        motion.mean_dx,
                        motion.mean_dy,
                        motion.speed_px_per_frame,
                        motion.angle_rad.to_degrees(),
                        motion.valid_ratio
                    );
                }
                draw_arrow(window, &mut frame, &motion);
                format!(
                    "dx {:.1}  dy {:.1}  speed {:.1} px/f  angle {:.1} deg",
                    motion.mean_dx,
                    motion.mean_dy,
                    motion.speed_px_per_frame,
                    motion.angle_rad.to_degrees()
                )
            }
            Ok(None) => "warming up...".to_string(),
            Err(err) => {
                println!("motion error: {err:?}");
                "motion error".to_string()
            }
        };

        let _ = window.put_text(&mut frame, &text, Point::new(10, 30), 0.6, Color::GREEN, 2);

        window.show_frame(&frame)?;
        frame_index += 1;

        match window.wait_event()? {
            WindowSignals::KeepProcessing => {}
            WindowSignals::CLoseApplication => break,
        }
    }

    Ok(())
}

fn draw_arrow(window: &MainWindow, frame: &mut CvlMat, motion: &Motion) {
    let center = Point::new(frame.columns() / 2, frame.rows() / 2);
    let end = Point::new(
        center.x + (motion.mean_dx * 10.0) as i32,
        center.y + (motion.mean_dy * 10.0) as i32,
    );

    let _ = window.arrowed_line(frame, center, end, Color::RED, 2);
}
