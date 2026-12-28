# N-Gram Generation Toolkit

[![CI](https://github.com/ericqu/ngram-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/ericqu/ngram-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/ngram_rs.svg)](https://crates.io/crates/ngram_rs)
[![Downloads](https://img.shields.io/crates/d/ngram_rs.svg)](https://crates.io/crates/ngram_rs)
[![docs.rs](https://img.shields.io/docsrs/ngram_rs)](https://docs.rs/ngram_rs)
[![PyPI](https://img.shields.io/pypi/v/ngram_polars.svg?label=pypi%20ngram_polars)](https://pypi.org/project/ngram_polars/)
[![MSRV](https://img.shields.io/badge/MSRV-1.85-blue.svg)](#minimum-supported-rust-version)
[![License: MIT](https://img.shields.io/crates/l/ngram_rs.svg)](LICENSE)

A high-performance n-gram generation library with Rust core and Polars plugin integration.

## Project Structure
```
.
├── ngram_rs/ # Core Rust n-gram library
├── ngram_polars/ # Polars plugin for Python
└── Cargo.toml # Workspace configuration
```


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

### ngram_polars (Python Plugin)
A Polars plugin that exposes n-gram functionality to Python with:
- Native Polars expression integration
- Support for both eager and lazy evaluation
- Element-wise operations on string lists

## Quick Start

```python
# Python usage
import polars as pl
from ngram_polars import ngrams

df = pl.DataFrame({
    "words": [["the", "quick", "brown", "fox"]]
})

result = df.with_columns(
    ngrams=ngrams(pl.col("words"), n_range=[1, 2, 3], delimiter=" ")
)
```

```rust
// Rust usage
use ngram_rs::JoinedWords;

let mut joined = JoinedWords::default();
joined.set_words(["the", "quick", "brown", "fox"], " ");

for n in [1, 2, 3] {
    for ngram in joined.ngrams(n) {
        println!("{ngram}");
    }
}
```

**Planned deprecation:** the older functions of `ngram_rs` (`generate_ngrams`, `generate_ngrams_owned` and
`ngrams_as_iterator`) still work, but will be deprecated in a future version. Use `JoinedWords`, which accepts any
string type and is faster for n-grams of two words or more: see [how to replace them](ngram_rs/README.md#planned-deprecation).

## Performance
The library is optimized for:

- Minimal memory allocations through Cow<str>
- Specialized implementations for unigrams and bigrams
- Efficient windowing algorithms for higher-order n-grams
- No allocation per n-gram with `JoinedWords`, which the Polars plugin uses

## Development
`make test` checks and tests everything, `make bench` measures the core library,
`make coverage` reports the test coverage of the Rust code, `make polars_compat` tests the plugin with many versions of Polars, and `make ngram_polars_release` builds the wheels of all platforms.

## Minimum supported Rust version
`ngram_rs` requires Rust 1.85 or later, which CI checks.

## Changes
0.1.4:  Updated to Rust 1.101.0 and Polars 0.55.2. The plugin is about 4 times faster and is one wheel per platform for all Python versions from 3.10, see its [changes](ngram_polars/README.md#changes). `ngram_rs`: adds `JoinedWords`, which accepts any string type (`&str`, `String`...) and generates n-grams without allocating them; the older functions will be deprecated in a future version.
0.1.3:  Updated to Rust 1.96.1 and Polars 0.54.4
0.1.2:  Updated to Rust 1.93.1 and Polars 0.53.0 (dropped python 3.9 added 3.14)
