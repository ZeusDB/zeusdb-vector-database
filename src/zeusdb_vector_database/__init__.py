# ============================================================================
# zeusdb_vector_database/__init__.py
# ============================================================================

"""A vector database that runs inside your Python process.

Start with ``VectorDatabase``. Its ``create()`` makes an index, and
its ``load()`` opens a saved one. For a first index, see
https://docs.zeusdb.com/en/latest/vector_database/getting_started.html.
"""
#: The version of the installed ``zeusdb-vector-database`` package.
__version__ = "0.15.2"

# STEP 1: Configure logging FIRST, before anything can write a log record.
from .logging_config import _auto_configure_logging, shutdown_logging
_auto_configure_logging()  # Sets up the Python layer and the Rust extension

# Step 2: THEN import the Python shim that pulls in the Rust extension.
# imports the VectorDatabase class from the vector_database.py file
from .vector_database import VectorDatabase # noqa: E402

# Step 3: Re-export the types a caller receives and the logging controls.
#
# HNSWIndex and AddResult are exported so a caller can name the types create()
# and add() hand back, in an isinstance check or a return annotation. Neither
# can be constructed directly; an index comes from VectorDatabase.create or
# VectorDatabase.load.
#
# The three logging functions are exported because the documented programmatic
# logging recipe calls them at package level. init_logging and
# init_file_logging take their names from the #[pyfunction(name = ...)]
# attributes in bindings/python/src/logging.rs rather than from the Rust
# function names, and is_logging_initialized takes its Rust function's name.
#
# shutdown_logging, imported in step 1, completes and closes the log file. The
# extension completes it at exit as well, so a normally exiting process needs no
# call; it is exported for a caller that wants the file complete at a point of
# its own choosing.
from ._engine import (  # noqa: E402
    AddResult,
    HNSWIndex,
    init_file_logging,
    init_logging,
    is_logging_initialized,
)

__all__ = [
    "AddResult",
    "HNSWIndex",
    "VectorDatabase",
    "__version__",
    "init_file_logging",
    "init_logging",
    "is_logging_initialized",
    "shutdown_logging",
]
