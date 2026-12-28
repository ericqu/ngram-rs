from __future__ import annotations

from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

from polars.plugins import register_plugin_function

if TYPE_CHECKING:
    from collections.abc import Iterable

    import polars as pl

    # A private module of polars: only for type checkers, never needed at run time.
    from polars._typing import IntoExpr

__all__ = ["ngrams"]

PLUGIN_PATH = Path(__file__).parent


def ngrams(
    expr: IntoExpr, n_range: int | Iterable[int] = (1,), delimiter: str = " "
) -> pl.Expr:
    """Return, for each list of words, the list of its n-grams.

    expr: must be a pl.List(pl.String) column; cast other types first.

    n_range: the n-gram sizes to generate, in this order: `2`, `[1, 3]`, `range(1, 4)`...
    A size of 0, or larger than the number of words, generates nothing.

    delimiter: the string put between the words of an n-gram.

    A null list stays null, and null words are skipped: the words around them are joined.
    """
    if isinstance(n_range, (str, bytes)):
        raise TypeError("n_range must be an int or several, not a string")
    try:
        sizes = [index(n_range)]
    except TypeError:
        sizes = [index(n) for n in n_range]
    if any(n < 0 for n in sizes):
        raise ValueError(f"n-gram sizes cannot be negative: {sizes}")

    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name="ngrams",
        args=[expr],
        kwargs={"n_range": sizes, "delimiter": delimiter},
        is_elementwise=True,
    )
