"""Nulls, empty lists, chunks, input types, and how polars runs the expression."""

import polars as pl
import pytest
from ngram_polars import ngrams
from polars.exceptions import PolarsError

WORDS = [["a", "b", "c"], None, [], ["a", None, "b"], [None], ["x"]]
BIGRAMS = [["a b", "b c"], None, [], ["a b"], [], []]


@pytest.fixture
def df():
    return pl.DataFrame({"words": WORDS}, schema={"words": pl.List(pl.String)})


def bigrams(df):
    out = df.select(ngrams("words", [2])).to_series()
    assert out.dtype == pl.List(pl.String)
    return out.to_list()


def test_nulls_and_empty_lists(df):
    assert bigrams(df) == BIGRAMS


def test_no_row(df):
    assert bigrams(df.clear()) == []


@pytest.mark.parametrize("values", [[[]], [[None, None]], [[], None]])
def test_list_of_nulls(values):
    df = pl.DataFrame({"words": values})
    assert df.schema["words"] == pl.List(pl.Null)
    assert bigrams(df) == [None if v is None else [] for v in values]


def test_slice(df):
    assert bigrams(df[2:5]) == BIGRAMS[2:5]


def test_several_chunks(df):
    chunks = pl.concat([df, df[3:], df.clear(), df], rechunk=False)
    assert chunks.n_chunks() > 1
    assert bigrams(chunks) == BIGRAMS + BIGRAMS[3:] + BIGRAMS


def test_values_behind_a_null_list_are_ignored(df):
    masked = df.select(pl.when(pl.col("words").list.len() != 3).then("words"))
    assert bigrams(masked) == [None, None, [], None, [], []]


def test_long_and_multibyte_words():
    # polars stores strings of up to 12 bytes differently from longer ones
    words = ["é", "", "日本語", "a word longer than twelve bytes"]
    df = pl.DataFrame({"words": [words]})
    out = df.select(ngrams("words", [1, 2, 4], "→")).item().to_list()
    assert out == [
        *words,
        "é→",
        "→日本語",
        "日本語→a word longer than twelve bytes",
        "é→→日本語→a word longer than twelve bytes",
    ]


@pytest.mark.parametrize("n_range", [[1, 2], (1, 2), range(1, 3), iter([1, 2])])
def test_n_range_iterables(df, n_range):
    out = df.select(ngrams("words", n_range)).to_series().to_list()
    assert out[0] == ["a", "b", "c", "a b", "b c"]


def test_n_range_values(df):
    assert df.select(ngrams("words", 2)).to_series().to_list() == BIGRAMS
    assert df.select(ngrams("words")).to_series()[0].to_list() == ["a", "b", "c"]
    assert df.select(ngrams("words", [0, 9])).to_series()[0].to_list() == []
    assert df.select(ngrams("words", [])).to_series()[0].to_list() == []


@pytest.mark.parametrize("n_range", ["2", [1.5], ["1"], None])
def test_n_range_wrong_type(n_range):
    with pytest.raises(TypeError):
        ngrams("words", n_range)


def test_n_range_negative():
    with pytest.raises(ValueError, match="negative"):
        ngrams("words", [2, -1])


@pytest.mark.parametrize(
    "values", [["a b"], [1], [[1, 2, 3]], [[["a", "b"]]]], ids=str
)
def test_other_input_types_are_errors(values):
    df = pl.DataFrame({"words": values})
    with pytest.raises(PolarsError, match="List"):
        df.select(ngrams("words", [2]))
    with pytest.raises(PolarsError, match="List"):
        df.lazy().select(ngrams("words", [2])).collect()


def test_categorical_after_cast():
    df = pl.DataFrame(
        {"words": [["a", "b"]]}, schema={"words": pl.List(pl.Categorical)}
    )
    out = df.select(ngrams(pl.col("words").cast(pl.List(pl.String)), [2]))
    assert out.to_series().to_list() == [["a b"]]


def test_schema_and_name(df):
    lazy = df.lazy().select(ngrams("words", [2]), other=ngrams("words", [1]))
    expected = {"words": pl.List(pl.String), "other": pl.List(pl.String)}
    assert lazy.collect_schema() == expected
    assert lazy.collect().schema == expected


def test_streaming(df):
    big = pl.concat([df] * 5000)
    out = big.lazy().select(ngrams("words", [2])).collect(engine="streaming")
    assert out.to_series().to_list() == BIGRAMS * 5000


def test_filter_runs_before_ngrams(df):
    query = (
        df.lazy()
        .with_columns(bigrams=ngrams("words", [2]))
        .filter(pl.col("words").list.len() > 2)
    )
    plan = query.explain()
    assert plan.index("WITH_COLUMNS") < plan.index("FILTER"), plan
    assert query.collect()["bigrams"].to_list() == [BIGRAMS[0], BIGRAMS[3]]


def test_group_by_and_over():
    df = pl.DataFrame(
        {"g": [1, 2, 1], "words": [["a", "b"], ["c", "d"], ["e", "f"]]}
    )
    grouped = df.group_by("g", maintain_order=True).agg(ngrams("words", [2]))
    assert grouped["words"].to_list() == [[["a b"], ["e f"]], [["c d"]]]
    over = df.select(ngrams("words", [2]).over("g")).to_series()
    assert over.to_list() == [["a b"], ["c d"], ["e f"]]
