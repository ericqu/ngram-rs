"""Property test: the expression gives the same result as a few lines of Python."""

import polars as pl
from hypothesis import given
from hypothesis import strategies as st
from ngram_polars import ngrams

words = st.lists(st.one_of(st.none(), st.text(max_size=20)), max_size=8)
rows = st.lists(st.one_of(st.none(), words), max_size=8)


def expected(row, n_range, delimiter):
    if row is None:
        return None
    row = [word for word in row if word is not None]
    return [
        delimiter.join(row[start : start + n])
        for n in n_range
        for start in range(len(row) - n + 1)
    ]


@given(rows, rows, st.lists(st.integers(1, 10), max_size=4), st.text(max_size=3))
def test_same_as_python(rows, more_rows, n_range, delimiter):
    schema = {"words": pl.List(pl.String)}
    chunks = [pl.DataFrame({"words": r}, schema=schema) for r in (rows, more_rows)]
    df = pl.concat(chunks, rechunk=False)
    out = df.select(ngrams("words", n_range, delimiter)).to_series()
    assert out.to_list() == [expected(r, n_range, delimiter) for r in rows + more_rows]
