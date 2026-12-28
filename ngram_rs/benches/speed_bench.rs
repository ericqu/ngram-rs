//! `make bench`: the ways of generating the n-grams of a text of 20 or 1000 words.

use divan::{Bencher, black_box, counter::ItemsCount};
use ngram_rs::{JoinedWords, generate_ngrams, ngrams_as_iterator};

const LENS: [usize; 2] = [20, 1000];
const SIZES: [&[usize]; 4] = [&[1], &[2], &[3], &[1, 2, 3]];

fn main() {
    divan::main();
}

fn words(len: usize) -> Vec<String> {
    let text = "the quick brown fox jumps over a remarkably lazy dog";
    text.split(' ')
        .cycle()
        .take(len)
        .map(String::from)
        .collect()
}

#[divan::bench(args = SIZES, consts = LENS)]
fn vector<const LEN: usize>(bencher: Bencher, sizes: &[usize]) {
    let words = words(LEN);
    bencher
        .counter(ItemsCount::new(LEN))
        .bench(|| generate_ngrams(black_box(&words), sizes, None));
}

#[divan::bench(args = SIZES, consts = LENS)]
fn iterator<const LEN: usize>(bencher: Bencher, sizes: &[usize]) {
    let words = words(LEN);
    bencher.counter(ItemsCount::new(LEN)).bench(|| {
        ngrams_as_iterator(black_box(&words), sizes, None).for_each(|n| drop(black_box(n)))
    });
}

#[divan::bench(args = SIZES, consts = LENS)]
fn joined<const LEN: usize>(bencher: Bencher, sizes: &[usize]) {
    let words = words(LEN);
    let mut joined = JoinedWords::default();
    bencher.counter(ItemsCount::new(LEN)).bench_local(|| {
        joined.set_words(black_box(&words), " ");
        for &n in sizes {
            joined.ngrams(n).for_each(|n| {
                black_box(n);
            });
        }
    });
}
