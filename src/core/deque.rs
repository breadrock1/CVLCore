use std::collections::VecDeque;

#[derive(Clone)]
pub struct CvlMatDeque<T> {
    pub inner: VecDeque<T>,
}

impl<T> CvlMatDeque<T> {
    pub fn new(size: usize) -> Self {
        CvlMatDeque {
            inner: VecDeque::with_capacity(size),
        }
    }

    pub fn length(&self) -> usize {
        self.inner.len()
    }

    pub fn set_max_size(&mut self, queue_size: usize) {
        self.inner = VecDeque::with_capacity(queue_size)
    }

    pub fn max_size(&self) -> usize {
        self.inner.capacity()
    }

    pub fn get(&self, index: usize) -> Option<&T> {
        self.inner.get(index)
    }

    pub fn take_first(&mut self) -> Option<T> {
        self.inner.pop_front()
    }

    pub fn take_last(&mut self) -> Option<T> {
        self.inner.pop_back()
    }

    pub fn push(&mut self, value: T) {
        let curr_len = self.length();
        let curr_max = self.max_size();
        if curr_max == 0 {
            return;
        }

        match curr_len >= curr_max {
            false => self.inner.push_back(value),
            true => {
                let _ = self.inner.remove(0);
                self.inner.push_back(value);
            }
        }
    }
}

impl<T> Default for CvlMatDeque<T> {
    fn default() -> Self {
        CvlMatDeque {
            inner: VecDeque::<T>::with_capacity(5),
        }
    }
}

impl<T> From<Vec<T>> for CvlMatDeque<T> {
    fn from(value: Vec<T>) -> Self {
        let vec_size = value.len();
        let mut deque: CvlMatDeque<T> = CvlMatDeque::new(vec_size);
        value.into_iter().for_each(|item| deque.push(item));

        deque
    }
}

#[cfg(test)]
mod tests {
    use super::CvlMatDeque;
    use crate::core::CvlMat;
    use rstest::rstest;

    #[rstest]
    fn test_cvlmat_deque_i32() {
        let mut cvl_deque: CvlMatDeque<i32> = CvlMatDeque::default();
        for int_value in 1..10 {
            cvl_deque.push(int_value);
        }

        assert_eq!(5, *cvl_deque.get(0).expect("element 0 is missing"));
        assert_eq!(6, *cvl_deque.get(1).expect("element 1 is missing"));
        assert_eq!(7, *cvl_deque.get(2).expect("element 2 is missing"));
        assert_eq!(8, *cvl_deque.get(3).expect("element 3 is missing"));
        assert_eq!(9, *cvl_deque.get(4).expect("element 4 is missing"));
        assert_eq!(cvl_deque.max_size(), 5);
        assert_eq!(cvl_deque.length(), 5);
    }

    #[rstest]
    fn test_cvlmat_deque_mat() {
        let deque: CvlMatDeque<CvlMat> =
            CvlMatDeque::from((0..15).map(|_| CvlMat::default()).collect::<Vec<_>>());
        assert_eq!(deque.length(), 15);
    }

    #[rstest]
    fn test_take_first_last() {
        let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(3);
        deque.push(1);
        deque.push(2);
        deque.push(3);

        assert_eq!(deque.take_first(), Some(1));
        assert_eq!(deque.take_last(), Some(3));
        assert_eq!(deque.length(), 1);
    }

    #[rstest]
    fn test_from_vec() {
        let deque: CvlMatDeque<i32> = CvlMatDeque::from(vec![1, 2, 3]);
        assert_eq!(deque.length(), 3);
        assert_eq!(deque.get(0), Some(&1));
    }

    #[rstest]
    fn test_default_capacity() {
        let deque: CvlMatDeque<i32> = CvlMatDeque::default();
        assert_eq!(deque.max_size(), 5);
    }

    #[rstest]
    fn test_push_zero_capacity_is_noop() {
        let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(0);
        deque.push(1);
        assert_eq!(deque.length(), 0);
    }
}
