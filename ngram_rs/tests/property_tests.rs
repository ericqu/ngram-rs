//! Every way of generating n-grams gives the same result as the definition.

use ngram_rs::{JoinedWords, generate_ngrams, generate_ngrams_owned, ngrams_as_iterator};
use proptest::prelude::*;

/// The definition: for each size, each run of `n` words, joined.
fn expected(words: &[String], n_range: &[usize], delimiter: &str) -> Vec<String> {
    let mut ngrams = Vec::new();
    for &n in n_range {
        for start in 0..words.len() {
            if n > 0 && start + n <= words.len() {
                ngrams.push(words[start..start + n].join(delimiter));
            }
        }
    }
    ngrams
}

proptest! {
    #[test]
    fn all_apis_agree(
        words in prop::collection::vec("[a-zé→ ]{0,15}", 0..12),
        n_range in prop::collection::vec(0usize..15, 0..5),
        delimiter in "[ _→]{0,3}",
    ) {
        let expected = expected(&words, &n_range, &delimiter);

        prop_assert_eq!(&generate_ngrams(&words, &n_range, Some(&delimiter)), &expected);
        prop_assert_eq!(&generate_ngrams_owned(&words, &n_range, &delimiter), &expected);

        let mut joined = JoinedWords::default();
        joined.set_words(&words, &delimiter);
        let slices: Vec<_> = n_range.iter().flat_map(|&n| joined.ngrams(n)).collect();
        prop_assert_eq!(&slices, &expected);

        let mut iterator = ngrams_as_iterator(&words, &n_range, Some(&delimiter));
        for (i, ngram) in expected.iter().enumerate() {
            prop_assert_eq!(iterator.len(), expected.len() - i);
            let next = iterator.next();
            prop_assert_eq!(next.as_deref(), Some(ngram.as_str()));
        }
        prop_assert_eq!(iterator.len(), 0);
        prop_assert_eq!(iterator.next(), None);
        prop_assert_eq!(iterator.next(), None);
    }
}
