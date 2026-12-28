//! # Short example illustrating the library usage
//!
//! ```
//! use std::borrow::Cow;
//! use ngram_rs::generate_ngrams;
//!
//! let words = vec!["the".to_string(), "quick".to_string(), "brown".to_string()];
//! let ngrams = generate_ngrams(&words, &[1, 2], None);
//!
//! assert_eq!(ngrams, vec![
//!     Cow::Borrowed("the"),
//!     Cow::Borrowed("quick"),
//!     Cow::Borrowed("brown"),
//!     Cow::Owned("the quick".to_string()),
//!     Cow::Owned("quick brown".to_string()),
//! ]);
//! ```

use std::borrow::{Borrow, Cow};

// Tests the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// Number of n-grams of size `n` in `len` words: 0 when `n` is 0 or larger than `len`.
fn ngram_count(len: usize, n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (len + 1).saturating_sub(n)
    }
}

/// Generates n-grams from a sequence of words with configurable n-gram sizes and delimiter.
///
/// This function creates n-grams (contiguous sequences of n words) from the input words
/// for all specified n-values in the given range. It uses `Cow` (Copy on Write) to
/// avoid unnecessary allocations when possible.
///
/// # Arguments
///
/// * `words` - The input text as individual words: a slice of `String`, `&str`...
/// * `n_range` - The n-gram sizes to generate, in this order. A size of 0, or larger than
///   the number of words, generates nothing
/// * `delimiter` - Optional delimiter string to use between words in n-grams (defaults to space)
///
/// # Returns
///
/// A vector of `Cow<str>` where:
/// - Unigrams (n=1) are returned as `Cow::Borrowed` to avoid allocation
/// - Bigrams and higher n-grams are returned as `Cow::Owned` strings
pub fn generate_ngrams<'a, S: Borrow<str>>(
    words: &'a [S],
    n_range: &[usize],
    delimiter: Option<&str>,
) -> Vec<Cow<'a, str>> {
    let delimiter = delimiter.unwrap_or(" ");
    let total = n_range.iter().map(|&n| ngram_count(words.len(), n)).sum();
    let mut result = Vec::with_capacity(total);

    for &n in n_range {
        if ngram_count(words.len(), n) == 0 {
            continue;
        }

        match n {
            // For unigrams, we can use references directly
            1 => result.extend(words.iter().map(|w| Cow::Borrowed(w.borrow()))),
            // For bigrams, this is faster than the standard join
            2 => result.extend(words.windows(2).map(|window| {
                let (first, second) = (window[0].borrow(), window[1].borrow());
                let mut ngram = String::with_capacity(first.len() + delimiter.len() + second.len());
                ngram.push_str(first);
                ngram.push_str(delimiter);
                ngram.push_str(second);
                Cow::Owned(ngram)
            })),
            _ => result.extend(words.windows(n).map(|w| Cow::Owned(w.join(delimiter)))),
        }
    }

    result
}

/// Generates n-grams and returns owned strings.
///
/// This is a convenience wrapper around `generate_ngrams` that converts all results
/// to owned strings. When the n-grams are copied somewhere else anyway, such as into the
/// column of a data frame, [`JoinedWords`] is faster: it does not allocate each of them.
///
/// # Arguments
///
/// * `words` - The input text as individual words: a slice of `String`, `&str`...
/// * `n_range` - The n-gram sizes to generate, see [`generate_ngrams`]
/// * `delimiter` - Delimiter string to use between words in n-grams
///
/// # Returns
///
/// A vector of owned String objects containing all generated n-grams
///
/// # Examples
///
/// ```
/// use ngram_rs::generate_ngrams_owned;
///
/// let words = vec!["hello".to_string(), "world".to_string()];
/// let ngrams = generate_ngrams_owned(&words, &[2], "-");
///
/// assert_eq!(ngrams, vec!["hello-world".to_string()]);
/// ```
pub fn generate_ngrams_owned<S: Borrow<str>>(
    words: &[S],
    n_range: &[usize],
    delimiter: &str,
) -> Vec<String> {
    generate_ngrams(words, n_range, Some(delimiter))
        .into_iter()
        .map(|cow| cow.into_owned())
        .collect()
}

/// An iterator that generates n-grams lazily for memory-efficient processing.
///
/// This iterator produces n-grams on-demand rather than generating all at once,
/// which can be more memory efficient for large inputs or when only a subset of
/// n-grams is needed. Created by [`ngrams_as_iterator`].
#[derive(Debug)]
pub struct NGramIterator<'a, S = String> {
    words: &'a [S],
    /// The sizes left to generate, starting with the current one.
    n_range: &'a [usize],
    /// Start of the next n-gram of the current size.
    position: usize,
    delimiter: &'a str,
}

impl<'a, S: Borrow<str>> Iterator for NGramIterator<'a, S> {
    type Item = Cow<'a, str>;

    /// Returns the next n-gram in the sequence, or None when all n-grams have been generated.
    fn next(&mut self) -> Option<Self::Item> {
        while let Some((&n, next_sizes)) = self.n_range.split_first() {
            if self.position < ngram_count(self.words.len(), n) {
                let window = &self.words[self.position..self.position + n];
                self.position += 1;
                return Some(match window {
                    [word] => Cow::Borrowed(word.borrow()),
                    _ => Cow::Owned(window.join(self.delimiter)),
                });
            }
            self.n_range = next_sizes;
            self.position = 0;
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let total: usize = self
            .n_range
            .iter()
            .map(|&n| ngram_count(self.words.len(), n))
            .sum();
        let left = total - self.position;
        (left, Some(left))
    }
}

impl<S: Borrow<str>> ExactSizeIterator for NGramIterator<'_, S> {}
impl<S: Borrow<str>> std::iter::FusedIterator for NGramIterator<'_, S> {}

/// Creates an iterator that generates n-grams lazily.
///
/// This function is useful when you want to process n-grams one at a time
/// rather than generating all of them upfront, which can save memory for
/// large inputs.
///
/// # Arguments
///
/// * `words` - The input text as individual words: a slice of `String`, `&str`...
/// * `n_range` - The n-gram sizes to generate, see [`generate_ngrams`]
/// * `delimiter` - Optional delimiter string (defaults to space)
///
/// # Returns
///
/// An `NGramIterator` that yields n-grams as `Cow<str>` values
///
/// # Examples
///
/// ```
/// use std::borrow::Cow;
/// use ngram_rs::ngrams_as_iterator;
///
/// let words = vec!["a".to_string(), "b".to_string(), "c".to_string()];
/// let mut iter = ngrams_as_iterator(&words, &[2], Some("-"));
///
/// assert_eq!(iter.next(), Some(Cow::Owned("a-b".to_string())));
/// assert_eq!(iter.next(), Some(Cow::Owned("b-c".to_string())));
/// assert_eq!(iter.next(), None);
/// ```
pub fn ngrams_as_iterator<'a, S: Borrow<str>>(
    words: &'a [S],
    n_range: &'a [usize],
    delimiter: Option<&'a str>,
) -> NGramIterator<'a, S> {
    NGramIterator {
        words,
        n_range,
        position: 0,
        delimiter: delimiter.unwrap_or(" "),
    }
}

/// Words joined once, from which the n-grams of any size are borrowed.
///
/// An n-gram is a part of the joined text, so none of them is allocated. Reuse the same
/// value for many texts, with [`set_words`](Self::set_words), to also reuse its memory.
///
/// # Examples
///
/// ```
/// use ngram_rs::JoinedWords;
///
/// let mut joined = JoinedWords::default();
/// for (text, expected) in [("a b c", vec!["a-b", "b-c"]), ("d e", vec!["d-e"])] {
///     joined.set_words(text.split(' '), "-");
///     assert_eq!(joined.ngrams(2).collect::<Vec<_>>(), expected);
/// }
/// ```
#[derive(Debug, Default)]
pub struct JoinedWords {
    text: String,
    /// Where each word starts and ends in `text`.
    bounds: Vec<(usize, usize)>,
}

impl JoinedWords {
    /// Replaces the words, and the delimiter between them.
    pub fn set_words<I>(&mut self, words: I, delimiter: &str)
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        self.text.clear();
        self.bounds.clear();
        for word in words {
            if !self.bounds.is_empty() {
                self.text.push_str(delimiter);
            }
            let start = self.text.len();
            self.text.push_str(word.as_ref());
            self.bounds.push((start, self.text.len()));
        }
    }

    /// The n-grams of size `n`: none when `n` is 0 or larger than the number of words.
    pub fn ngrams(&self, n: usize) -> impl ExactSizeIterator<Item = &str> {
        (0..ngram_count(self.bounds.len(), n))
            .map(move |i| &self.text[self.bounds[i].0..self.bounds[i + n - 1].1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests basic n-gram generation with multiple n-values
    #[test]
    fn test_basic_ngrams() {
        let words = vec![
            "the".to_string(),
            "quick".to_string(),
            "brown".to_string(),
            "fox".to_string(),
        ];

        let result = generate_ngrams(&words, &[2, 3], None);
        assert_eq!(
            result,
            vec![
                Cow::<str>::Owned("the quick".to_string()),
                Cow::Owned("quick brown".to_string()),
                Cow::Owned("brown fox".to_string()),
                Cow::Owned("the quick brown".to_string()),
                Cow::Owned("quick brown fox".to_string()),
            ]
        );
    }

    /// Tests n-gram generation with custom delimiter
    #[test]
    fn test_custom_delimiter() {
        let words = vec!["a".to_string(), "b".to_string(), "c".to_string()];

        let result = generate_ngrams(&words, &[2], Some("-"));
        assert_eq!(
            result,
            vec![
                Cow::<str>::Owned("a-b".to_string()),
                Cow::Owned("b-c".to_string()),
            ]
        );
    }

    /// Tests n-gram generation with mixed n-values including unigrams
    #[test]
    fn test_mixed_n_range() {
        let words = vec!["x".to_string(), "y".to_string(), "z".to_string()];

        let result = generate_ngrams(&words, &[1, 3], None);
        assert_eq!(
            result,
            vec![
                Cow::Borrowed("x"),
                Cow::Borrowed("y"),
                Cow::Borrowed("z"),
                Cow::Owned("x y z".to_string()),
            ]
        );
    }

    /// Tests the iterator-based implementation
    #[test]
    fn test_ngram_iterator() {
        let words = vec!["1".to_string(), "2".to_string(), "3".to_string()];
        let mut iter = ngrams_as_iterator(&words, &[1, 2], None);

        assert_eq!(iter.next(), Some(Cow::Borrowed("1")));
        assert_eq!(iter.next(), Some(Cow::Borrowed("2")));
        assert_eq!(iter.next(), Some(Cow::Borrowed("3")));
        assert_eq!(iter.next(), Some(Cow::Owned("1 2".to_string())));
        assert_eq!(iter.next(), Some(Cow::Owned("2 3".to_string())));
        assert_eq!(iter.next(), None);
    }

    /// Tests the owned strings version
    #[test]
    fn test_owned_version() {
        let words = vec!["alpha".to_string(), "beta".to_string()];
        let result = generate_ngrams_owned(&words, &[2], "+");

        assert_eq!(result, vec!["alpha+beta".to_string()]);
    }

    /// Sizes that give nothing are skipped, whatever their position
    #[test]
    fn test_sizes_without_ngrams() {
        let words = ["a", "b"];
        let n_range = [0, 3, 2, usize::MAX, 1];

        assert_eq!(generate_ngrams(&words, &n_range, None), ["a b", "a", "b"]);
        assert!(generate_ngrams::<&str>(&[], &n_range, None).is_empty());
        assert!(generate_ngrams(&words, &[], None).is_empty());
    }

    /// Repeated sizes are generated as many times, in the order given
    #[test]
    fn test_order_and_repeated_sizes() {
        let result = generate_ngrams(&["a", "b"], &[2, 1, 2], None);
        assert_eq!(result, ["a b", "a", "b", "a b"]);
    }

    /// Only unigrams are borrowed
    #[test]
    fn test_borrowed_unigrams() {
        let words = ["a".to_string(), "b".to_string()];
        let result = generate_ngrams(&words, &[1, 2], None);
        assert!(matches!(result[0], Cow::Borrowed(_)));
        assert!(matches!(result[2], Cow::Owned(_)));
    }

    /// Reusing the buffer leaves nothing of the previous words
    #[test]
    fn test_joined_words_reused() {
        let mut joined = JoinedWords::default();
        assert_eq!(joined.ngrams(1).len(), 0);

        joined.set_words(["one", "two", "three"], "--");
        assert_eq!(joined.ngrams(3).collect::<Vec<_>>(), ["one--two--three"]);
        joined.set_words(["é", ""], "→");
        assert_eq!(joined.ngrams(1).collect::<Vec<_>>(), ["é", ""]);
        assert_eq!(joined.ngrams(2).collect::<Vec<_>>(), ["é→"]);
        joined.set_words([""; 0], "→");
        assert_eq!(joined.ngrams(1).len(), 0);
    }
}
