use opencv::core::{CV_64FC4, CV_8UC1};

use crate::core::CvlMat;

pub(crate) struct MatPool {
    buffers: Vec<CvlMat>,
    capacity: usize,
}

impl MatPool {
    pub fn new(capacity: usize) -> Self {
        MatPool {
            buffers: Vec::new(),
            capacity,
        }
    }

    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        self.buffers.truncate(capacity);
    }

    pub fn acquire(&mut self, rows: i32, cols: i32, typ: i32) -> CvlMat {
        let position = self.buffers.iter().position(|buffer| {
            buffer.rows() == rows && buffer.columns() == cols && buffer.typ() == typ
        });

        match position {
            Some(index) => {
                let mut buffer = self.buffers.swap_remove(index);
                buffer.clear_statistic();
                buffer
            }
            None => CvlMat::default(),
        }
    }

    pub fn recycle(&mut self, mut buffer: CvlMat) {
        let typ = buffer.typ();
        if typ != CV_8UC1 && typ != CV_64FC4 {
            return;
        }

        if self.buffers.len() >= self.capacity {
            return;
        }

        buffer.clear_statistic();
        self.buffers.push(buffer);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.buffers.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{CvlMat, Statistic};
    use opencv::core::{Mat, MatTraitConst, Scalar, CV_8UC1, CV_8UC3};
    use rstest::rstest;

    fn mat_cvl(rows: i32, cols: i32, typ: i32) -> CvlMat {
        CvlMat::new(
            Mat::new_rows_cols_with_default(rows, cols, typ, Scalar::all(0.0))
                .expect("failed to create a pool Mat"),
        )
    }

    #[rstest]
    fn test_reuse_same_geometry() {
        let mut pool = MatPool::new(4);
        let buffer = mat_cvl(4, 4, CV_8UC1);
        let ptr = buffer.frame().data();
        pool.recycle(buffer);
        let reused = pool.acquire(4, 4, CV_8UC1);
        assert_eq!(reused.frame().data(), ptr);
    }

    #[rstest]
    fn test_geometry_mismatch_not_reused() {
        let mut pool = MatPool::new(4);
        let buffer = mat_cvl(4, 4, CV_8UC1);
        let ptr = buffer.frame().data();
        pool.recycle(buffer);
        let missing = pool.acquire(5, 5, CV_8UC1);
        assert_eq!(missing.rows(), 0);
        assert_eq!(pool.acquire(4, 4, CV_8UC1).frame().data(), ptr);
    }

    #[rstest]
    fn test_recycle_rejects_foreign_type() {
        let mut pool = MatPool::new(4);
        pool.recycle(mat_cvl(4, 4, CV_8UC3));
        assert_eq!(pool.len(), 0);
    }

    #[rstest]
    fn test_recycle_clears_statistic() {
        let mut pool = MatPool::new(4);
        let mut buffer = mat_cvl(4, 4, CV_8UC1);
        buffer.set_statistic(Statistic::new(1, 2, 3, 4));
        pool.recycle(buffer);
        assert!(pool.acquire(4, 4, CV_8UC1).statistic().is_none());
    }

    #[rstest]
    fn test_capacity_bound() {
        let mut pool = MatPool::new(1);
        pool.recycle(mat_cvl(4, 4, CV_8UC1));
        pool.recycle(mat_cvl(4, 4, CV_8UC1));
        assert_eq!(pool.len(), 1);
    }
}
