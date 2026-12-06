use opencv::core::{Mat, Scalar, CV_8UC3};

use crate::core::CvlMat;
use crate::ui::{Color, MainWindow, Point};

fn sum(frame: &CvlMat) -> f64 {
    opencv::core::sum_elems(frame.frame())
        .expect("failed to sum the drawing canvas")
        .0
        .iter()
        .sum()
}

#[rstest::rstest]
fn test_put_text_changes_pixels() {
    let window = MainWindow::new("test");
    let mut frame = canvas();
    let before = sum(&frame);

    window
        .put_text(&mut frame, "ok", Point::new(2, 20), 0.8, Color::GREEN, 1)
        .expect("failed to draw text");

    assert_ne!(sum(&frame), before);
}

#[rstest::rstest]
fn test_arrowed_line_changes_pixels() {
    let window = MainWindow::new("test");
    let mut frame = canvas();
    let before = sum(&frame);

    window
        .arrowed_line(
            &mut frame,
            Point::new(2, 2),
            Point::new(30, 30),
            Color::RED,
            1,
        )
        .expect("failed to draw an arrow");

    assert_ne!(sum(&frame), before);
}

fn canvas() -> CvlMat {
    let mat = Mat::new_rows_cols_with_default(32, 32, CV_8UC3, Scalar::all(0.0))
        .expect("failed to create a drawing canvas");

    CvlMat::new(mat)
}
