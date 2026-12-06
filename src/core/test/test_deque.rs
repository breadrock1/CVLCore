use crate::core::{CvlMat, CvlMatDeque};

#[rstest::rstest]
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

#[rstest::rstest]
fn test_cvlmat_deque_mat() {
    let deque: CvlMatDeque<CvlMat> =
        CvlMatDeque::from((0..15).map(|_| CvlMat::default()).collect::<Vec<_>>());
    assert_eq!(deque.length(), 15);
}

#[rstest::rstest]
fn test_take_first_last() {
    let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(3);
    deque.push(1);
    deque.push(2);
    deque.push(3);

    assert_eq!(deque.take_first(), Some(1));
    assert_eq!(deque.take_last(), Some(3));
    assert_eq!(deque.length(), 1);
}

#[rstest::rstest]
fn test_from_vec() {
    let deque: CvlMatDeque<i32> = CvlMatDeque::from(vec![1, 2, 3]);
    assert_eq!(deque.length(), 3);
    assert_eq!(deque.get(0), Some(&1));
}

#[rstest::rstest]
fn test_default_capacity() {
    let deque: CvlMatDeque<i32> = CvlMatDeque::default();
    assert_eq!(deque.max_size(), 5);
}

#[rstest::rstest]
fn test_push_zero_capacity_is_noop() {
    let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(0);
    deque.push(1);
    assert_eq!(deque.length(), 0);
}
