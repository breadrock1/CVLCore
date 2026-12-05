use opencv::core::Mat;
use opencv::hub_prelude::VideoCaptureTrait;
use opencv::videoio::{VideoCapture, CAP_ANY};
use std::str::FromStr;

use crate::native::CvlMat;
use crate::errors::{StreamError, StreamResult};

pub enum StreamSource {
    VideoFile,
    WebCamera,
    RtspStream,
}

pub struct CaptureStream {
    capture: VideoCapture,
    api: i32,
}

impl CaptureStream {
    pub fn new() -> Self {
        CaptureStream::default()
    }

    pub fn open_stream(&mut self, address: &str, source_type: StreamSource) -> StreamResult<()> {
        let vcap = &mut self.capture;
        let open_result = match source_type {
            StreamSource::VideoFile => vcap.open_file(address, self.api),
            StreamSource::RtspStream => vcap.open_file(address, self.api),
            StreamSource::WebCamera => match i32::from_str(address) {
                Ok(port) => vcap.open(port, self.api),
                Err(_) => Ok(false),
            },
        };

        match open_result {
            Ok(_) => Ok(()),
            Err(err) => {
                let msg = format!("Failed open passed file {}: {}", address, err);
                Err(StreamError::OpenStream(msg))
            }
        }
    }

    pub fn read_frame(&mut self) -> StreamResult<CvlMat> {
        let mut frame = Mat::default();
        match self.capture.read(&mut frame).unwrap() {
            false => Err(StreamError::NextFrameError),
            true => Ok(CvlMat::from(frame)),
        }
    }

    pub fn close_stream(&mut self) -> StreamResult<()> {
        match self.capture.release() {
            Ok(_) => Ok(()),
            Err(_) => Err(StreamError::CloseStream),
        }
    }
}

impl Default for CaptureStream {
    fn default() -> Self {
        let capture = VideoCapture::default().unwrap();
        CaptureStream {
            capture,
            api: CAP_ANY,
        }
    }
}
