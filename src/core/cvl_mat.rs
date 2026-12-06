use opencv::core::{Mat, Scalar};
use opencv::core::{MatTraitConst, MatTraitConstManual, MatTraitManual};
use std::ops::Deref;

use crate::core::Statistic;

#[derive(Default)]
pub struct CvlMat {
    frame: Mat,
    statistic: Option<Statistic>,
}

impl CvlMat {
    pub fn new(image: Mat) -> Self {
        CvlMat {
            frame: image,
            statistic: None,
        }
    }

    pub fn typ(&self) -> i32 {
        self.frame().typ()
    }

    pub fn dims(&self) -> i32 {
        self.frame().dims()
    }

    pub fn rows(&self) -> i32 {
        self.frame().rows()
    }

    pub fn columns(&self) -> i32 {
        self.frame().cols()
    }

    pub fn channels(&self) -> i32 {
        self.frame().channels()
    }

    pub fn bytes_data(&self) -> *const u8 {
        self.frame.data()
    }

    pub fn statistic(&self) -> Option<&Statistic> {
        self.statistic.as_ref()
    }

    pub fn set_statistic(&mut self, statistic: Statistic) {
        self.statistic = Some(statistic);
    }

    pub fn clear_statistic(&mut self) {
        self.statistic = None;
    }

    pub fn take_statistic(&mut self) -> Option<Statistic> {
        self.statistic.take()
    }

    pub fn try_clone(&self) -> opencv::Result<Self> {
        Ok(CvlMat {
            frame: self.frame.try_clone()?,
            statistic: self.statistic.clone(),
        })
    }

    pub fn frame(&self) -> &Mat {
        &self.frame
    }

    pub fn frame_mut(&mut self) -> &mut Mat {
        &mut self.frame
    }

    pub fn set_frame(&mut self, frame: Mat) {
        self.frame = frame;
    }

    pub fn to_slice(&self) -> opencv::Result<&[u8]> {
        let frame = self.frame();
        frame.data_bytes()
    }

    pub fn to_f64_vec(&self) -> opencv::Result<Vec<f64>> {
        let data = self.frame.data_bytes()?;
        Ok(data.iter().map(|f| f64::from(*f)).collect())
    }

    pub fn to_scalar_vec(&self) -> Vec<f64> {
        let cvl_scalars: Vec<Vec<Scalar>> =
            self.frame().to_vec_2d::<Scalar>().unwrap_or(Vec::default());

        let mut new_vec = Vec::new();
        for row_elem in cvl_scalars.into_iter() {
            for scal in row_elem.into_iter() {
                new_vec.extend_from_slice(scal.0.as_slice());
            }
        }

        new_vec
    }

    pub fn try_new_with_data(rows: i32, cols: i32, typ: i32, bytes: &[u8]) -> opencv::Result<Self> {
        let mut frame = Mat::new_rows_cols_with_default(rows, cols, typ, Scalar::all(0.0))?;
        let expected_len = frame.data_bytes()?.len();

        if bytes.len() != expected_len {
            return Err(opencv::Error::new(
                opencv::core::StsBadArg,
                format!("Expected {expected_len} bytes for Mat, got {}", bytes.len()),
            ));
        }

        frame.data_bytes_mut()?.copy_from_slice(bytes);
        Ok(CvlMat::new(frame))
    }
}

impl From<Mat> for CvlMat {
    fn from(value: Mat) -> Self {
        CvlMat::new(value)
    }
}

impl Deref for CvlMat {
    type Target = Mat;

    fn deref(&self) -> &Self::Target {
        self.frame()
    }
}
