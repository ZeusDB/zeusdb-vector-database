//! The names the binding reads Python objects by, such as the keys of a hit.
//! Each is one Python string, which the process keeps.

use pyo3::prelude::*;
use pyo3::types::PyString;

/// A function for each name, and [`make`], which makes every string.
macro_rules! names {
    ($($name:ident = $text:literal),+ $(,)?) => {
        $(
            #[allow(clippy::disallowed_macros)]
            pub(crate) fn $name(py: Python<'_>) -> &Bound<'_, PyString> {
                pyo3::intern!(py, $text)
            }
        )+

        /// Make the string of every name.
        pub(crate) fn make(py: Python<'_>) {
            $($name(py);)+
        }
    };
}

names! {
    ascontiguousarray = "ascontiguousarray",
    bit_length = "bit_length",
    id = "id",
    index = "index",
    metadata = "metadata",
    newbyteorder = "newbyteorder",
    numbers = "numbers",
    numpy = "numpy",
    operator = "operator",
    rational = "Rational",
    real = "Real",
    require = "require",
    score = "score",
    vector = "vector",
}
