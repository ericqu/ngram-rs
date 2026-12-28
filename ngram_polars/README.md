# ngram_polars - N-Gram Generation for Polars

A high-performance Polars plugin for generating n-grams from text data in Python.

## Installation

```bash
pip install ngram-polars
```
The x86-64 wheels need a CPU with AVX2 (x86-64-v3: Intel since 2013, AMD since 2015, except some low-end models).
On an older CPU, or a virtual machine that hides AVX2, install from source: `pip install --no-binary ngram-polars ngram-polars` (needs Rust).

# Basic example
```python
import polars as pl
from ngram_polars import ngrams

df = pl.DataFrame({
    "id": [1, 2],
    "words": [
        ["the", "quick", "brown", "fox"],
        ["hello", "world"]
    ]
})

# Generate bigrams
result = df.with_columns(
    bigrams=ngrams(pl.col("words"), n_range=[2])
)
```

# more advanced examples

```python
# Multiple n-gram sizes
df.with_columns(
    multi_ngrams=ngrams(pl.col("words"), n_range=[1, 2, 3])
)

# Custom delimiter
df.with_columns(
    underscored=ngrams(pl.col("words"), n_range=[2], delimiter="_")
)

# Lazy evaluation
(df.lazy()
   .with_columns(
       ngrams=ngrams(pl.col("words"), n_range=[2, 3])
   )
   .collect()
)
```

## API Reference

`ngrams(expr, n_range, delimiter)`
Generate n-grams from a list of strings.

### Parameters:
- `expr: IntoExpr` - Polars expression representing a list of strings
- `n_range: int | Iterable[int]` - One or several n-gram sizes to generate, such as `2`, `[1, 3]` or `range(1, 4)` (default: 1)
- `delimiter: str` - String delimiter between words (default: " ")
### Returns:
- `pl.Expr` - Expression that generates lists of n-gram strings

### Behavior:
- Returns a new list column containing all generated n-grams
- Works element-wise on list columns: one list of n-grams for each list of words
- The n-grams are in the order of `n_range`; a size of 0, or larger than the number of words, generates nothing
- A null list stays null; null words are skipped, and the words around them are joined
- The column must be a `pl.List(pl.String)`: other types raise a `polars.exceptions.ComputeError`. Cast them first, for example `ngrams(pl.col("words").cast(pl.List(pl.String)), 2)`
- Supports both eager and lazy evaluation

### Performance Tips
- Use Lazy Evaluation: For large datasets, use lazy evaluation to optimize query planning
- Batch N-Gram Sizes: Generate multiple n-gram sizes in one call when possible
- Choose Appropriate N-Range: Only generate the n-gram sizes you actually need

### Requirements
- Python 3.10 or later
- Compatible with both eager and lazy Polars APIs

<!-- polars-compat:start -->
ngram_polars 0.1.4 works with Python polars 1.25.0 to 2.2.0 (tested: 2.2.0, 2.1.0, 2.0.0, 1.44.2, 1.43.2, 1.42.1, 1.41.2, 1.40.1, 1.39.3, 1.38.1, 1.37.1, 1.36.1, 1.35.2, 1.34.0, 1.33.1, 1.32.3, 1.31.0, 1.30.0, 1.29.0, 1.28.1, 1.27.1, 1.26.0, 1.25.2, 1.25.0).
<!-- polars-compat:end -->

## Changes
0.1.4:
 - about 4 times faster.
 - one wheel per platform for all Python versions from 3.10 (abi3), so it also installs on future Python versions.
 - polars can now move a filter before the n-grams, which are then only generated for the rows kept.
 - `n_range` also accepts an integer or a `range`.
 - lists of anything but strings are now an error; they used to give empty lists.
 - the oldest supported version of Polars is declared, and tested.
 - updated to Rust 1.101.0 and Polars 0.55.2.

0.1.3:  Updated to Rust 1.96.1 and Polars 0.54.4

0.1.2:  Updated to Rust 1.93.1 and Polars 0.53.0 (dropped python 3.9 added 3.14)
