# CVLCore

[![GitHub version](https://img.shields.io/badge/version-v1.1.0-green?labelColor=dark)](https://img.shields.io/badge/version-v1.1.0-green?labelColor=dark)
[![Minimum rustc 1.87](https://img.shields.io/badge/rustc-1.87+-blue.svg)](https://rust-lang.github.io/rfcs/2495-min-rust-version.html)
[![Build](https://github.com/breadrock1/CVLCore/actions/workflows/master.yml/badge.svg)](https://github.com/breadrock1/CVLCore/actions/workflows/master.yml)

CVLCore is a Rust library for continuous analysis of a video stream (file, webcam or
RTSP). It builds a "vibration image" of changing pixels and computes per-channel
statistics and rolling dispersion, which client software uses to detect macro- and
micro-movement in the scene.

![Example of performance](resources/test_video_vibro.gif)

## Features

- Vibration pipeline: grayscale -> Canny -> frame-window difference -> neighbourhood
  filtering -> four-level vibration image -> `Statistic` -> rolling `Dispersion`.
- Typestate API that owns its state between frames; the chain is created once and
  reused for the whole stream.
- Optional ROI, downscale and Farneback optical-flow stages in the fluent pipeline.
- Adaptive Canny thresholds outside the pipeline: `MedianSigma`, `Otsu`, `Adaptive`
  (Otsu thresholds gated by an adaptive mask) and `Manual`.
- Standalone Farneback `MotionAnalyzer` with direction, speed and valid-pixel ratio.
- Capture from a video file, webcam or RTSP stream.
- HighGUI helpers (`put_text`, `arrowed_line`) and library-owned `Point`/`Color`
  types, so drawing overlays does not require importing OpenCV.
- Internal `Mat` buffer pool and reusable scratch buffers to reduce per-frame
  allocations; `CvlMat` is not `Clone` (use `try_clone()`).
- Criterion benchmarks for core operations, statistics, deque, Canny modes,
  optical flow and cold/steady-state pipeline runs.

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

## Project layout

| Path | Responsibility |
|---|---|
| `src/api/` | Typestate `ChainStage`, stage markers, `ProcessingSettings` |
| `src/core/` | Stateless OpenCV operations, `CvlMat`, statistics, buffer pool, deque |
| `src/analysis/` | Adaptive Canny thresholds and Farneback motion analysis |
| `src/stream.rs` | `CaptureStream` for files, webcams and RTSP |
| `src/ui/` | HighGUI window and OpenCV-free drawing types |
| `examples/` | Interactive demos |
| `tests/` | Fixture-based integration tests |
| `benches/` | Criterion benchmark suite |

## Development directions

These are the directions tracked in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
Items marked as done are available today; the rest are candidates for future work.

### Architecture and API

- Done: typestate `ChainStage`, explicit `roi` / `downscale` / `optical_flow` stages,
  reusable state and buffer pool.
- Iterator/async adapter: `for dispersion in chain.process_stream(capture)`.
- Batch API for offline video processing.
- Stable public error API and `TryFrom` instead of panics in constructors.
- Feature flags (`opencv`, `ui`, `ffi`) so the core can be used without HighGUI.
- Fully hide OpenCV types from the public API (drawing types are already hidden).
- C/Python/WASM bindings; Python is the most requested analyst workflow.

### Performance

- Done: one ROI, downscale before Canny, reusable buffers, Criterion benchmarks.
- Multiple ROI/masks and processing only the regions of interest.
- `rayon` for parallel processing of several streams or zones.
- Fewer `Mat` clones and allocations per frame.
- SIMD/GPU (OpenCV CUDA) for high resolutions and many streams.
- Benchmarks in CI with a per-frame latency budget as a regression gate.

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

### Reliability and quality

- No panics on expected errors; fuzz/property tests for empty and malformed frames.
- CI matrix of OpenCV versions and platforms (Linux/macOS/Windows).
- Checks for resolution changes, RTSP disconnects and frozen frames.
- Documented warm-up and window guarantees.

### Product and integration

- CLI: file/RTSP -> dispersion CSV and event clips.
- Service daemon with Prometheus metrics and health checks.
- Multi-stream RTSP aggregator with zones and profiles.
- Calibration tool: tune `neighbours`/`window_size`/`color_bounds` on a recording.
- Dashboard with a dispersion timeline and event fragments.

### Roadmap

| Horizon | Steps |
|---|---|
| **Now** | Finish the `core`/`api` refactoring; keep unit and integration tests green; keep README/AGENTS/DEVELOPMENT in sync; release a minor version with the new API |
| **Next** | Multiple ROI/masks; EWMA/CUSUM and alarm hysteresis; calibration tool; CI benchmarks and a frame budget; "file -> CSV/clips" example |
| **Later** | Iterator/async API; Python bindings; multi-stream service with Prometheus; camera-motion compensation; ML anomaly classifier; GPU |

## Limitations and risks

- Global camera motion raises dispersion across the whole scene; stabilization or
  compensation is required.
- Auto-exposure, lamp flicker and sensor noise produce false spikes; ROI, downscale
  and the `neighbours` threshold help.
- Absolute dispersion values depend on resolution, optics and the scene, so alarm
  thresholds must be calibrated per installation.
- Warm-up, resolution changes and settings changes clear history; clients must handle
  the pause in output.
- Video of people is sensitive data. Medical, biometric and psychophysiology use
  requires consent, a legal basis and validation.
- This is not a medical device or a certified instrument; results are research and
  decision-support only.

## Documentation

- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — algorithm, application scenarios,
  limitations and the detailed roadmap.
- `cargo doc --all-features --no-deps` — API reference.

## License

GNU AFFERO GENERAL PUBLIC LICENSE
