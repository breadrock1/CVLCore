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
