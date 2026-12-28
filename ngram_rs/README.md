# N-Gram Generation Toolkit

A high-performance n-gram generation library with Rust core and Polars plugin integration.

## Features

- **Blazing Fast**: Optimized Rust implementation for n-gram generation
- **Memory Efficient**: Uses `Cow` (Copy-on-Write) for minimal allocations
- **Flexible N-Ranges**: Generate n-grams for multiple values of n simultaneously
- **Custom Delimiters**: Support for any string delimiter between tokens
- **Polars Integration**: Seamless integration with Polars DataFrames
- **Iterator Support**: Lazy n-gram generation for memory-constrained environments

## Components

### ngram_rs (Core Library)
The core Rust library providing:
- Four different APIs for various use cases
- Optimized implementations for common cases (unigrams, bigrams)
- Iterator-based lazy generation

## Quick Start

`JoinedWords` is the recommended API. It accepts any string type (`&str`, `String`...), no n-gram is allocated as they
are borrowed from it, and its memory is reused from one text to the next.

```rust
use ngram_rs::JoinedWords;

let mut joined = JoinedWords::default();
for text in ["the quick brown fox", "hello world"] {
    joined.set_words(text.split(' '), " ");
    for n in [1, 2, 3] {
        for ngram in joined.ngrams(n) {
            println!("{ngram}");
        }
    }
}
```

## Planned deprecation
`generate_ngrams`, `generate_ngrams_owned` and `ngrams_as_iterator` only accept a slice of `String`, and allocate every
n-gram of two words or more. They still work and give no compiler warning, but will be deprecated in a future version:
use `JoinedWords` in new code.

To replace them, give the words and the delimiter to `set_words`, then call `ngrams` for each size:

| Instead of | Use |
| --- | --- |
| `generate_ngrams(&words, &n_range, None)` | `n_range.iter().flat_map(\|&n\| joined.ngrams(n))`, collected into a `Vec<&str>` |
| `generate_ngrams_owned(&words, &n_range, " ")` | the same with `.map(String::from)`, collected into a `Vec<String>` |
| `ngrams_as_iterator(&words, &n_range, None)` | the same, without collecting |

```rust
use ngram_rs::{JoinedWords, generate_ngrams, generate_ngrams_owned};

let words = ["the", "quick", "brown", "fox"].map(String::from);
let n_range = [1, 2, 3];

let mut joined = JoinedWords::default();
joined.set_words(&words, " "); // the older functions use a space when the delimiter is `None`

let ngrams: Vec<&str> = n_range.iter().flat_map(|&n| joined.ngrams(n)).collect();
assert_eq!(ngrams, generate_ngrams(&words, &n_range, None));

let owned: Vec<String> = ngrams.into_iter().map(String::from).collect();
assert_eq!(owned, generate_ngrams_owned(&words, &n_range, " "));
```

The n-grams are borrowed from `joined`: copy those to keep before calling `set_words` again.
For unigrams alone, use the words themselves: joining them first is slower.

## Performance
The library is optimized for:

- Minimal memory allocations through Cow<str>
- Specialized implementations for unigrams and bigrams
- Efficient windowing algorithms for higher-order n-grams
- No allocation per n-gram with `JoinedWords`, which the Polars plugin uses

Rust 1.85 or later is required.
