use opencv::core::{Mat, MatTraitConst, Scalar, CV_8UC1, CV_8UC3};

use crate::core::{CvlMat, MatPool, Statistic};

#[rstest::rstest]
fn test_reuse_same_geometry() {
    let mut pool = MatPool::new(4);
    let buffer = mat_cvl(4, 4, CV_8UC1);
    let ptr = buffer.frame().data();
    pool.recycle(buffer);
    let reused = pool.acquire(4, 4, CV_8UC1);
    assert_eq!(reused.frame().data(), ptr);
}

#[rstest::rstest]
fn test_geometry_mismatch_not_reused() {
    let mut pool = MatPool::new(4);
    let buffer = mat_cvl(4, 4, CV_8UC1);
    let ptr = buffer.frame().data();
    pool.recycle(buffer);
    let missing = pool.acquire(5, 5, CV_8UC1);
    assert_eq!(missing.rows(), 0);
    assert_eq!(pool.acquire(4, 4, CV_8UC1).frame().data(), ptr);
}

#[rstest::rstest]
fn test_recycle_rejects_foreign_type() {
    let mut pool = MatPool::new(4);
    pool.recycle(mat_cvl(4, 4, CV_8UC3));
    assert_eq!(pool.len(), 0);
}

#[rstest::rstest]
fn test_recycle_clears_statistic() {
    let mut pool = MatPool::new(4);
    let mut buffer = mat_cvl(4, 4, CV_8UC1);
    buffer.set_statistic(Statistic::new(1, 2, 3, 4));
    pool.recycle(buffer);
    assert!(pool.acquire(4, 4, CV_8UC1).statistic().is_none());
}

#[rstest::rstest]
fn test_capacity_bound() {
    let mut pool = MatPool::new(1);
    pool.recycle(mat_cvl(4, 4, CV_8UC1));
    pool.recycle(mat_cvl(4, 4, CV_8UC1));
    assert_eq!(pool.len(), 1);
}

fn mat_cvl(rows: i32, cols: i32, typ: i32) -> CvlMat {
    CvlMat::new(
        Mat::new_rows_cols_with_default(rows, cols, typ, Scalar::all(0.0))
            .expect("failed to create a pool Mat"),
    )
}
