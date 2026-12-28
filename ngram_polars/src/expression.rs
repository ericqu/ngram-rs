use ngram_rs::JoinedWords;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use pyo3_polars::export::polars_arrow::array::{
    Array, ListArray, MutableBinaryViewArray, Utf8ViewArray,
};
use pyo3_polars::export::polars_arrow::offset::Offsets;
use serde::Deserialize;

#[derive(Deserialize)]
struct NGramsKwargs {
    n_range: Vec<usize>,
    #[serde(default = "default_delimiter")]
    delimiter: String,
}

fn default_delimiter() -> String {
    " ".to_string()
}

fn list_of_strings() -> DataType {
    DataType::List(Box::new(DataType::String))
}

/// Output type of the expression, which also rejects a column that is not a list of strings.
///
/// `List(Null)` is accepted: it is the type polars gives to a column of empty lists.
fn ngrams_output(fields: &[Field]) -> PolarsResult<Field> {
    let field = &fields[0];
    let accepted = match field.dtype() {
        DataType::List(inner) => matches!(**inner, DataType::String | DataType::Null),
        _ => false,
    };
    polars_ensure!(
        accepted,
        SchemaMismatch: "expected a `List(String)` column, got `{}`; cast it with `.cast(pl.List(pl.String))`",
        field.dtype()
    );
    Ok(Field::new(field.name().clone(), list_of_strings()))
}

/// The n-grams of each list of `lists`. A null list stays null, and null words are skipped.
fn ngrams_chunk(
    lists: &ListArray<i64>,
    kwargs: &NGramsKwargs,
    joined: &mut JoinedWords,
) -> PolarsResult<ListArray<i64>> {
    let words: &Utf8ViewArray = lists
        .values()
        .as_any()
        .downcast_ref()
        .ok_or_else(|| polars_err!(SchemaMismatch: "expected a list of strings"))?;

    let mut ngrams = MutableBinaryViewArray::<str>::new();
    let mut offsets = Offsets::<i64>::with_capacity(lists.len());
    for row in 0..lists.len() {
        let before = ngrams.len();
        // The values behind a null list are undefined: do not read them.
        if lists.is_valid(row) {
            let (start, end) = lists.offsets().start_end(row);
            joined.set_words((start..end).filter_map(|i| words.get(i)), &kwargs.delimiter);
            for &n in &kwargs.n_range {
                ngrams.extend_values(joined.ngrams(n));
            }
        }
        offsets.try_push(ngrams.len() - before)?;
    }

    let ngrams: Utf8ViewArray = ngrams.freeze();
    let dtype = ListArray::<i64>::default_datatype(ngrams.dtype().clone());
    ListArray::try_new(
        dtype,
        offsets.into(),
        ngrams.boxed(),
        lists.validity().cloned(),
    )
}

#[polars_expr(output_type_func=ngrams_output)]
fn ngrams(inputs: &[Series], kwargs: NGramsKwargs) -> PolarsResult<Series> {
    // Does nothing to a list of strings, and gives a list of nulls the same layout.
    let input = inputs[0].cast(&list_of_strings())?;
    let lists = input.list()?;

    let mut joined = JoinedWords::default();
    let chunks = lists
        .downcast_iter()
        .map(|chunk| ngrams_chunk(chunk, &kwargs, &mut joined));
    let out = ListChunked::try_from_chunk_iter(lists.name().clone(), chunks)?;
    Ok(out.into_series())
}
