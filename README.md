# CVLCore

[![GitHub version](https://img.shields.io/badge/version-v1.1.0-green?labelColor=dark)](https://img.shields.io/badge/version-v1.1.0-green?labelColor=dark)
[![Minimum rustc 1.97](https://img.shields.io/badge/rustc-1.97+-blue.svg)](https://rust-lang.github.io/rfcs/2495-min-rust-version.html)
[![Build](https://github.com/breadrock1/CVLCore/actions/workflows/ci.yml/badge.svg)](https://github.com/breadrock1/CVLCore/actions/workflows/ci.yml)

The CVLCore project is an opportunity for continuous analysis of a video stream with 
the functionality of calibrating parameters to generate a vibro-image, including 
calculating statistics of changes in vibrating pixels. Based on this information, 
the final client software provides the ability to detect macro/micro movement in the 
shooting area of both the video file and the broadcast.

| Original/Vibration video example                         |
|----------------------------------------------------------|
| ![Cars highway (original)](resources/cars-highway.gif)   |
| ![People camera (original)](resources/people-camera.gif) |


## Application scenarios

### Equipment and structure vibration monitoring

Pumps, fans, compressors, conveyors, bridges and loaded beams. A camera looks at the
object; rising dispersion means new or stronger oscillation. Suitable for **relative**
monitoring and early warning, not metrology: pixel amplitude depends on distance,
optics and resolution. Useful: an ROI on a specific component, baseline comparison and
alarm hysteresis.

### Security and motion detection

The algorithm needs no background model and works on moving contours. It fits simple
"motion / no motion" scenarios, perimeters and empty rooms. Limitations: global camera
motion, abrupt lighting changes and sensor noise all raise dispersion; for complex
scenes it is better combined with background subtraction or optical flow.

### Industrial control

Conveyor jams, a loose part, machine vibration, product "jitter" on a line. An ROI and a
dispersion threshold are often enough. The value is a cheap sensor on top of an existing
camera, with no contact with the equipment.

### Medicine and biometrics (research context)

Chest micro-movements (breathing), tremor, face anti-spoofing by micro-movements. The
library can be a **component** of such a solution, but it is not a medical device:
validation, lighting control, synchronization and legal approvals are required. Canny
alone is not enough for color-based pulse (rPPG); a separate
photoplethysmographic channel is needed.

### Psychophysiology and "lie detection"

Micro-movements and micro-expressions are a popular topic, but the scientific basis of
a "contact lie detector" is weak. Treat it only as a research scenario, with ethical
constraints, informed consent and no accuracy promises. The library provides raw
metrics, not a judgement about a person.

### Camera and stream quality control

Dispersion near zero means a "frozen" frame or a static scene; spikes mean camera
shake, refocusing or compression artifacts. Useful for monitoring camera fleets, video
walls and RTSP streams.

### Biomechanics, sports, HCI

Micro-gestures, tremor, fine motor skills, motion analysis in sports. High FPS, short
exposure and a stable camera matter here; the algorithm provides a fast "raw" activity
signal that can be aggregated by zone.

### Additional scenarios

- Art installations and interactive installations based on motion.
- Monitoring zone occupancy/activity where personal identification is not needed.
- Checking tripod and camera-mount stability.


## Development directions

Items marked as done are available today; the rest are candidates for future work.

### Algorithms

- Done: Otsu/adaptive Canny modes and Farneback optical flow.
- Background subtraction (MOG2/KNN) as an alternative motion detector.
- Global camera-motion compensation (stabilization) before differencing.
- Phase-based motion magnification for visualizing micro-oscillations.
- Temporal filters (band-pass) for isolating vibration frequencies.
- Sub-pixel accuracy and "pixel -> millimetre" calibration for applied tasks.

### Detection and statistics

- EWMA/CUSUM/z-score on top of dispersion for robust alarms.
- Hysteresis and event confirmation time to remove chatter.
- Per-channel and per-zone thresholds, configurable profiles.
- ML classifier on the dispersion time series (anomaly/normal) without storing video.
- Separate `Statistic`/`Dispersion` for several ROIs.

## Quick start

```toml
[dependencies]
cvlcore = { git = "https://github.com/breadrock1/CVLCore" }
```

### Vibration pipeline

```rust
use cvlcore::{ChainStage, CvlMat};

let mut chain = ChainStage::default();

while let Ok(frame) = capture.read_frame() {
    let result = chain
        .with_frame(frame)
        .process()
        .grayscale()
        .canny()
        .reduce_abs()
        .vibration()
        .statistic();

    if let Some(dispersion) = result.dispersion() {
        // the client decides whether this is an event
    }

    match result.get_result() {
        Ok(vibration) => window.show_frame(vibration),
        Err(err) => println!("processing error: {err:?}"),
    }
}
```

Until the frame window is full, `reduce_abs` returns
`ProcessingError::NotEnoughFrames`; this is normal warm-up, not a failure. Rolling
dispersion first appears once `frames_count` frame statistics have been collected.

### ROI, downscale and optical flow

The optional stages can be added explicitly to the typestate chain:

```rust
let result = chain
    .with_frame(frame)
    .process()
    .roi(Roi::new(0, 0, 320, 180))
    .grayscale()
    .downscale(0.5)
    .optical_flow()
    .canny()
    .reduce_abs()
    .vibration()
    .statistic();

if let Some(motion) = result.motion() {
    println!("dx={} dy={}", motion.mean_dx, motion.mean_dy);
}
```

The original `process().grayscale().canny()` chain keeps working and takes ROI and
downscale from `ProcessingSettings`. With an ROI the output stays full-frame: the
result is pasted into the ROI position and everything outside it is zero. Statistics
and dispersion cover only the ROI. Downscale reduces the grayscale frame before Canny
(`INTER_AREA`) and stretches the vibration result back (`INTER_NEAREST`); alarm
thresholds should be recalibrated when it is enabled.

### Analysis API

The `analysis` module is independent of `ChainStage` and is intended for experiments
and custom pipelines.

```rust
use cvlcore::analysis::{canny_with_threshold, CannyOptions, CannyThreshold};

let options = CannyOptions {
    threshold: CannyThreshold::Otsu { low_ratio: 0.5 },
    ..Default::default()
};
let diagnostics = canny_with_threshold(&gray, &mut edges, &options)?;
println!("low={} high={}", diagnostics.low, diagnostics.high);
```

```rust
use cvlcore::analysis::{MotionAnalyzer, MotionSettings};

let mut motion = MotionAnalyzer::new(MotionSettings::default())?;
if let Some(m) = motion.update(&gray)? {
    println!(
        "dx={} dy={} speed={} px/frame",
        m.mean_dx, m.mean_dy, m.speed_px_per_frame
    );
}
```

The first frame (and the first frame after `reset`, `set_settings` or a geometry
change) returns `None`. `MotionSettings::scale` converts working-resolution
displacements to source pixels (for example, `1.0 / downscale`).

### Drawing overlays

```rust
use cvlcore::ui::{Color, MainWindow, Point};

window.put_text(&mut frame, "motion", Point::new(10, 30), 0.6, Color::GREEN, 2)?;
window.arrowed_line(&mut frame, from, to, Color::RED, 2)?;
```

## Build and test

System OpenCV and `libclang`/`llvm` are required (the `opencv` crate builds bindings
against the local OpenCV installation).

```bash
cargo build
cargo test                              # unit + integration tests
cargo test --lib                        # core unit tests
cargo test --test test_api              # ChainStage integration tests
cargo bench                             # Criterion benchmarks
cargo doc --all-features --no-deps      # API documentation
```

Examples open HighGUI windows and need a display and a video source:

```bash
cargo run --example file_example -- path/to/video.mp4
cargo run --example rtsp_example -- rtsp://user:pass@host/stream
cargo run --example web_cam_example          # device index "0"
cargo run --example compute_statistic -- path/to/video.mp4
cargo run --example adaptive_canny -- path/to/video.mp4 otsu   # median|otsu|adaptive|manual
cargo run --example optical_flow -- path/to/video.mp4
cargo run --example roi_example -- path/to/video.mp4 [x y width height]
cargo run --example downscale_example -- path/to/video.mp4 [factor]
```

## License

GNU AFFERO GENERAL PUBLIC LICENSE
