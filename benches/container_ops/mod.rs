use std::hint::black_box;

use criterion::{criterion_group, BatchSize, Criterion};
use cvlcore::core::CvlMatDeque;

pub fn deque_criterion(c: &mut Criterion) {
    let mut group = c.benchmark_group("container deque");

    group.bench_function("push_bounded", |b| {
        let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(5);
        b.iter(|| {
            deque.push(black_box(1));
            black_box(deque.length());
        });
    });

    group.bench_function("push_growing", |b| {
        b.iter(|| {
            let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(5);
            for value in 0..5 {
                deque.push(black_box(value));
            }
            black_box(deque.length());
        });
    });

    group.bench_function("take_first", |b| {
        b.iter_batched(
            || {
                let mut deque: CvlMatDeque<i32> = CvlMatDeque::new(5);
                for value in 0..5 {
                    deque.push(value);
                }
                deque
            },
            |mut deque| black_box(deque.take_first()),
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(deque, deque_criterion);
