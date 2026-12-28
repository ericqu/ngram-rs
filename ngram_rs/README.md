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


```rust
use ngram_rs::generate_ngrams;

let words = ["the", "quick", "brown", "fox"]; // or a Vec<String>
let ngrams = generate_ngrams(&words, &[1, 2, 3], Some(" "));
assert_eq!(ngrams.len(), 9);
```

To process many texts, `JoinedWords` is the fastest: the n-grams are borrowed from it, and its memory is reused.

```rust
use ngram_rs::JoinedWords;

let mut joined = JoinedWords::default();
for text in ["the quick brown fox", "hello world"] {
    joined.set_words(text.split(' '), "_");
    for bigram in joined.ngrams(2) {
        println!("{bigram}");
    }
}
```

## Performance
The library is optimized for:

- Minimal memory allocations through Cow<str>
- Specialized implementations for unigrams and bigrams
- Efficient windowing algorithms for higher-order n-grams
- No allocation per n-gram with `JoinedWords`, which the Polars plugin uses

Rust 1.85 or later is required.
