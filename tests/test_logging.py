"""Logging configuration through environment variables, exercised in subprocesses."""

import errno
import logging
import multiprocessing
import os
import re
import sys
import subprocess
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from helpers import IN_FULL, OWN_PIPE, WAIT_AT_A_LOCK, ends_in_full

# ------------------------------------------------------------
# Test 46: Logging: stderr target + JSON format
# ------------------------------------------------------------
def test_logging_json_stderr_subprocess(tmp_path):

    code = r"""
import numpy as np
import zeusdb_vector_database as zdb
v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=8)
vals = np.random.rand(3, 8).astype('float32').tolist()
idx.add({'vectors': vals})
"""

    env = os.environ.copy()
    env.update({
        "ZEUSDB_LOG_LEVEL": "debug",
        "ZEUSDB_LOG_FORMAT": "json",
        "ZEUSDB_LOG_TARGET": "stderr",
    })

    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )

    stderr = proc.stderr.decode("utf-8", errors="ignore")
    stdout = proc.stdout.decode("utf-8", errors="ignore")

    def first_json_line(text: str):
        for ln in text.splitlines():
            if ln.strip().startswith("{"):
                return ln
        return None

    line = first_json_line(stderr) or first_json_line(stdout)
    assert line, f"No JSON log lines found.\nSTDERR:\n{stderr}\n\nSTDOUT:\n{stdout}"
    entry = json.loads(line)
    assert isinstance(entry, dict)
    assert "level" in entry and "fields" in entry and "timestamp" in entry

# ------------------------------------------------------------
# Outgrowing expected_size warns once
# ------------------------------------------------------------
def test_expected_size_overgrowth_warns_exactly_once(tmp_path):
    """An index that outgrows its declaration says so, once.

    expected_size is a capacity hint and exceeding it is legal, so this is a
    warning and not an error. What it costs is m, which the factory derives from
    expected_size at construction and which no add() revises, and nothing else
    tells a caller their index has outgrown the value they declared. Three
    separate add() calls cross and stay past the threshold, and exactly one
    line is emitted.
    """
    log_file = tmp_path / "overgrowth.log"

    code = r"""
import numpy as np
import zeusdb_vector_database as zdb
idx = zdb.VectorDatabase().create('hnsw', dim=8, expected_size=10)
rng = np.random.default_rng(4242)
for _ in range(3):
    idx.add({'vectors': rng.random((40, 8)).astype('float32').tolist()})
assert idx.get_vector_count() == 120
"""

    env = os.environ.copy()
    env.update({
        "ZEUSDB_LOG_LEVEL": "info",
        "ZEUSDB_LOG_FORMAT": "json",
        "ZEUSDB_LOG_TARGET": "file",
        "ZEUSDB_LOG_FILE": str(log_file),
    })

    subprocess.run(
        [sys.executable, "-c", ends_in_full(code)],
        env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    assert log_file.exists()
    text = log_file.read_text(encoding="utf-8", errors="ignore")
    lines = [ln for ln in text.splitlines() if "expected_size_exceeded" in ln]
    assert len(lines) == 1, f"expected one warning, got {len(lines)}"
    entry = json.loads(lines[0])
    assert entry["level"] == "WARN"
    # Reported on the add() that crossed the threshold, which is the first of
    # the three, not on the final count.
    assert entry["fields"]["live_records"] == 40
    assert entry["fields"]["expected_size"] == 10


# ------------------------------------------------------------
# Test 47: Logging: autolog disabled prevents file init
# ------------------------------------------------------------
def test_logging_disabled_autoinit(tmp_path):

    log_file = tmp_path / "noinit.log"

    code = r"""
import numpy as np
import zeusdb_vector_database as zdb
# If autologging is truly disabled, creating/using the index shouldn't create a file-based subscriber.
v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=8)
vals = np.random.rand(2, 8).astype('float32').tolist()
idx.add({'vectors': vals})
"""

    env = os.environ.copy()
    env.update({
        "ZEUSDB_DISABLE_AUTOLOG": "1",
        "ZEUSDB_LOG_LEVEL": "debug",          # would normally create logs
        "ZEUSDB_LOG_FORMAT": "json",
        "ZEUSDB_LOG_TARGET": "file",
        "ZEUSDB_LOG_FILE": str(log_file),
    })

    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert completed.returncode == 0

    # With autolog disabled, neither layer configures a file writer, so nothing
    # is written at all. Both layers honour ZEUSDB_DISABLE_AUTOLOG, the name
    # this test sets, as well as ZEUSDB_DISABLE_AUTO_LOGGING.
    assert not log_file.exists()
    assert list(tmp_path.iterdir()) == []

# ------------------------------------------------------------
# The hits a search counts
# ------------------------------------------------------------
_SEARCH_COUNTS = r"""
import numpy as np
import zeusdb_vector_database as zdb
v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=4)
vals = np.arange(24, dtype='float32').reshape(6, 4)
idx.add({'vectors': vals.tolist(), 'ids': [f'r{i}' for i in range(6)]})
idx.search(vals[:3], top_k=2)
idx.search(vals[0], top_k=4)
"""


def test_search_complete_counts_the_hits_of_every_page(tmp_path):
    """results_count of a search_complete record is the hits of every page
    of a batch, and the hits of the one page of a single query."""
    log_file = tmp_path / "zeus.log"
    _run_script_with_logging_env(
        _SEARCH_COUNTS,
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )
    entries = _json_lines(log_file.read_text(encoding="utf-8", errors="ignore"))
    counts = [entry["fields"]["results_count"] for entry in entries
              if entry["fields"].get("operation") == "search_complete"]
    assert counts == [6, 4]

# ------------------------------------------------------------
# The environment matrix
# ------------------------------------------------------------
# _auto_configure_logging() is guarded by a module level _logging_configured
# flag and the engine sets its logging up once in a process, so a second
# combination set in one process has no effect. One subprocess per combination
# is the only shape that exercises the matrix.
_WORKLOAD = r"""
import numpy as np
import zeusdb_vector_database as zdb
v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=8)
vals = np.random.rand(4, 8).astype('float32').tolist()
idx.add({'vectors': vals})
idx.search(vals[0], top_k=2)
"""


def _run_with_logging_env(**overrides):
    """Run the workload with a clean environment plus the named settings.

    Every ZEUSDB_ variable is stripped first, since one that the parent pytest
    process was started with would leak into the child and the combination
    under test would not be the one running. PYTEST_CURRENT_TEST is dropped for
    the same reason, since it drives _detect_environment.
    """
    return _run_script_with_logging_env(_WORKLOAD, **overrides)


def _run_script_with_logging_env(script, **overrides):
    """The body of _run_with_logging_env, for a workload other than the default."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k != "PYTEST_CURRENT_TEST"}
    env.update(overrides)

    proc = subprocess.run(
        [sys.executable, "-c", ends_in_full(script)],
        env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return (proc.stdout.decode("utf-8", errors="ignore"),
            proc.stderr.decode("utf-8", errors="ignore"))


def _json_lines(text):
    entries = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("{"):
            entries.append(json.loads(stripped))
    return entries

# ------------------------------------------------------------
# Test 83: Logging: debug level, JSON format, target left unset
# ------------------------------------------------------------
def test_logging_env_debug_json_defaults_to_stderr():
    stdout, stderr = _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
    )

    # With no ZEUSDB_LOG_TARGET and no log file, the target is stderr, so
    # nothing lands on stdout.
    entries = _json_lines(stderr)
    assert entries, f"No JSON log lines on stderr.\nSTDERR:\n{stderr}"
    assert _json_lines(stdout) == []

    for entry in entries:
        assert set(entry) >= {"level", "fields", "timestamp", "target"}
        assert "message" in entry["fields"]
        assert entry["target"].startswith("zeusdb_vector_database")

    levels = {entry["level"] for entry in entries}
    # debug is the point of this combination, so a DEBUG record must appear.
    assert "DEBUG" in levels
    assert "INFO" in levels

    messages = [entry["fields"]["message"] for entry in entries]
    assert any("HNSW index created successfully" in m for m in messages)
    assert any("Vector addition completed" in m for m in messages)

# ------------------------------------------------------------
# Test 84: Logging: trace level, human format
# ------------------------------------------------------------
def test_logging_env_trace_human():
    stdout, stderr = _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="trace",
        ZEUSDB_LOG_FORMAT="human",
    )

    lines = [ln for ln in stderr.splitlines() if ln.strip()]
    assert lines, f"No log lines on stderr.\nSTDERR:\n{stderr}"
    assert stdout == ""

    # Human format is not JSON.
    assert not any(ln.lstrip().startswith("{") for ln in lines)

    # Every line opens with an RFC 3339 timestamp followed by a level token.
    pattern = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z\s+(TRACE|DEBUG|INFO|WARN|ERROR)\b")
    matches = [pattern.match(ln) for ln in lines]
    assert all(matches), lines[:3]

    levels = {m.group(1) for m in matches if m is not None}
    # trace is the only level that produces TRACE records, and it is the clause
    # that distinguishes this combination from the debug one.
    assert "TRACE" in levels
    assert "INFO" in levels

    # The initialization record reports the configuration it resolved.
    init = [ln for ln in lines if "ZeusDB logging initialized successfully" in ln]
    assert len(init) == 1
    assert "format=human" in init[0]
    assert "target=stderr" in init[0]
    assert init[0].split()[1] == "TRACE"

# ------------------------------------------------------------
# What one add() writes at info in the human format
# ------------------------------------------------------------
# One add() of `count` records on an index created with `config`. The script
# writes a line to stderr before the add() and one after it, so the lines
# between them are the add()'s.
_ONE_ADD = r"""
import sys
import numpy as np
import zeusdb_vector_database as zdb
index = zdb.VectorDatabase().create("hnsw", dim=8, expected_size=2000,
                                    quantization_config={config!r})
vectors = np.random.default_rng(0).random(({count}, 8), dtype=np.float32)
sys.stderr.write("add starts\n")
sys.stderr.flush()
index.add(dict(ids=["r" + str(i) for i in range({count})], embeddings=vectors))
sys.stderr.write("add ends\n")
sys.stderr.flush()
"""
# A span's enter or exit line in the human format: the time, the level, the
# path of spans from the outermost, then enter or exit and the span's fields.
_SPAN_LINE = re.compile(r"^\S+\s+(?:INFO|DEBUG)\s+(?:\w+:)*(\w+): (enter|exit)(?: |$)")
_OPERATION = re.compile(r'operation="(\w+)"')


def _lines_of_one_add(count, config):
    """Each line one add() writes at info in the human format, as the name of
    a span with enter or exit, or as the operation a record names."""
    _, stderr = _run_script_with_logging_env(
        _ONE_ADD.format(count=count, config=config),
        ZEUSDB_LOG_LEVEL="info",
        ZEUSDB_LOG_FORMAT="human",
        ZEUSDB_LOG_TARGET="stderr",
    )
    lines = stderr.splitlines()
    written = lines[lines.index("add starts") + 1:lines.index("add ends")]
    named = []
    for line in written:
        span = _SPAN_LINE.match(line)
        operation = _OPERATION.search(line)
        assert span or operation, line
        named.append(" ".join(span.groups()) if span else operation.group(1))
    return named


def test_an_add_at_info_writes_its_span_and_its_operation_record():
    """At info in the human format an add() of a thousand records writes the
    enter and exit lines of its own span and its operation record, as an
    add() of one record does."""
    for count in (1000, 1):
        assert _lines_of_one_add(count, None) == ["add enter", "add_vectors_complete", "add exit"]


@pytest.mark.parametrize("config", [
    {"type": "pq", "subvectors": 2, "training_size": 1000},
    {"type": "int8", "training_size": 1000},
], ids=["pq", "int8"])
def test_an_add_that_trains_at_info_enters_the_span_of_the_training_once(config):
    """An add() whose records reach the training size enters the span of the
    training once, where training starts, with the spans that fit and
    install it inside."""
    spans = [name for name in _lines_of_one_add(1200, config)
             if name.endswith((" enter", " exit"))]
    assert spans == ["add enter", "run_training enter", "fit_training enter", "fit_training exit",
                     "install_training enter", "install_training exit", "run_training exit",
                     "add exit"]


_ONE_ID_THREE_TIMES = r"""
import zeusdb_vector_database as zdb
index = zdb.VectorDatabase().create("hnsw", dim=2)
twice = [{"id": "a", "values": [0.1, 0.2]}, {"id": "a", "values": [0.3, 0.4]}]
index.add(twice, overwrite=True)
index.add(twice[:1], overwrite=False)
"""


def test_the_log_record_of_a_record_left_out_for_its_id_carries_the_overwrite_of_the_call():
    """A call that gives an id twice stores the first record, and one with
    overwrite=False keeps the record the index holds. The log record of each
    names the id and carries the overwrite that the call was given."""
    _, stderr = _run_script_with_logging_env(
        _ONE_ID_THREE_TIMES,
        ZEUSDB_LOG_LEVEL="warning",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="stderr",
    )
    left_out = [entry["fields"] for entry in _json_lines(stderr)
                if entry["fields"].get("reason") == "already_exists"]
    assert [(fields["vector_id"], fields.get("overwrite")) for fields in left_out] == [
        ("a", True), ("a", False)]
    assert {fields["message"] for fields in left_out} == {
        "Vector already exists, so the record is not stored"}

# ------------------------------------------------------------
# Test 85: Logging: error level, file target
# ------------------------------------------------------------
def test_logging_env_error_level_file_target(tmp_path):
    log_file = tmp_path / "zeus.log"

    stdout, stderr = _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="error",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )

    # The file target diverts everything away from the console.
    assert stdout == ""
    assert stderr == ""

    # One file, the one the caller named. Both layers open it, and nothing
    # creates a dated sibling.
    written = sorted(p.name for p in tmp_path.glob("*"))
    assert written == ["zeus.log"]

    # At error level a clean run produces no records at all.
    assert log_file.stat().st_size == 0

# ------------------------------------------------------------
# Test 86: Logging: the file target writes to the file that was named
# ------------------------------------------------------------
def test_logging_env_file_target_writes_to_the_named_file(tmp_path):
    """ZEUSDB_LOG_FILE names the file, and the records land in it.

    Rotation is asked for through ZEUSDB_LOG_ROTATION rather than imposed.
    """
    log_file = tmp_path / "zeus.log"

    _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )

    assert log_file.exists()
    assert log_file.stat().st_size > 0

    # No dated sibling is created alongside it.
    assert [p.name for p in tmp_path.glob("*")] == ["zeus.log"]

    entries = _json_lines(log_file.read_text(encoding="utf-8", errors="ignore"))
    assert entries
    assert "DEBUG" in {entry["level"] for entry in entries}
    messages = [entry["fields"]["message"] for entry in entries]
    assert any("HNSW index created successfully" in m for m in messages)

    # The resolved destination is named in the log itself, so a caller who
    # cannot find the output can read where it went.
    assert any("ZeusDB file logging writing to resolved path" in m for m in messages)
    resolved = [
        entry["fields"]["log_file"]
        for entry in entries
        if "log_file" in entry["fields"]
    ]
    assert resolved
    assert os.path.basename(resolved[0]) == "zeus.log"

# ------------------------------------------------------------
# Test 101: ZEUSDB_LOG_ROTATION=never writes the file that was named
# ------------------------------------------------------------
def test_log_rotation_never_writes_the_named_file(tmp_path):
    """never is the default, and naming it explicitly does the same thing.

    This is the pair of test 102. Between them they pin both values of the knob
    that decides whether the file target rotates.
    """
    log_file = tmp_path / "zeus.log"

    _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
        ZEUSDB_LOG_ROTATION="never",
    )

    assert [p.name for p in tmp_path.glob("*")] == ["zeus.log"]
    assert log_file.stat().st_size > 0

    entries = _json_lines(log_file.read_text(encoding="utf-8", errors="ignore"))
    init = [e for e in entries if e["fields"].get("operation") == "logging_init_file"]
    assert len(init) == 1
    assert init[0]["fields"]["rotation"] == "never"
    assert os.path.basename(init[0]["fields"]["log_file"]) == "zeus.log"

# ------------------------------------------------------------
# Test 102: ZEUSDB_LOG_ROTATION=daily bounds disk growth
# ------------------------------------------------------------
def test_log_rotation_daily_writes_a_dated_file(tmp_path):
    """daily is the way to keep the file from growing without bound.

    The rotating appender reads ZEUSDB_LOG_FILE as a directory plus a base name
    and appends the UTC date, so the Rust records land in a file that is not the
    one the caller typed. The startup record names the resolved path, which is
    what makes the dated file discoverable.
    """
    log_file = tmp_path / "zeus.log"

    _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
        ZEUSDB_LOG_ROTATION="daily",
    )

    written = sorted(p.name for p in tmp_path.glob("*"))
    dated = [name for name in written if name != "zeus.log"]
    assert len(dated) == 1
    dated = dated[0]
    assert dated.startswith("zeus.log.")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", dated[len("zeus.log."):])

    # The Rust records are in the dated file, not the name the caller typed,
    # which is the whole reason the resolved path has to be reported.
    entries = _json_lines((tmp_path / dated).read_text(encoding="utf-8", errors="ignore"))
    assert entries
    assert "DEBUG" in {entry["level"] for entry in entries}
    messages = [entry["fields"]["message"] for entry in entries]
    assert any("HNSW index created successfully" in m for m in messages)

    init = [e for e in entries if e["fields"].get("operation") == "logging_init_file"]
    assert len(init) == 1
    assert init[0]["fields"]["rotation"] == "daily"
    assert os.path.basename(init[0]["fields"]["log_file"]) == dated

    # The Python file handler opens the name it was given and does not rotate,
    # so under daily the named path is created and stays empty, because nothing
    # in this package logs through the Python logger. Asserted rather than
    # expected. Under never the two layers share one file and this does not
    # arise.
    assert log_file.exists()
    assert log_file.stat().st_size == 0

# ------------------------------------------------------------
# Test 103: an unrecognised rotation value falls back to never and says so
# ------------------------------------------------------------
def test_log_rotation_unrecognised_value_warns_and_falls_back(tmp_path):
    """A knob that bounds disk growth must not fail silently.

    Falling back to never without a word would leave a caller who mistyped
    daily believing rotation was on while the file grew unbounded. The import
    warns of the value, so the warning is visible at every level.
    """
    log_file = tmp_path / "zeus.log"

    _, stderr = _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
        ZEUSDB_LOG_ROTATION="dayly",
    )

    assert [p.name for p in tmp_path.glob("*")] == ["zeus.log"]
    assert ("UserWarning: Invalid ZEUSDB_LOG_ROTATION='dayly'. Valid values: daily, never. "
            "Using default: never") in stderr

    entries = _json_lines(log_file.read_text(encoding="utf-8", errors="ignore"))
    init = [e for e in entries if e["fields"].get("operation") == "logging_init_file"
            and e["level"] == "INFO"]
    assert len(init) == 1
    assert init[0]["fields"]["rotation"] == "never"

# ------------------------------------------------------------
# Test 91: the documented disable flag reaches both layers
# ------------------------------------------------------------
@pytest.mark.parametrize(
    "flag", ["ZEUSDB_DISABLE_AUTO_LOGGING", "ZEUSDB_DISABLE_AUTOLOG"]
)
def test_disable_flag_stops_both_layers(tmp_path, flag):
    """The published name and the deprecated alias both disable both layers.

    ZEUSDB_DISABLE_AUTO_LOGGING is what the documentation site and the package
    README name, and either name leaves both layers as they are.
    """
    log_file = tmp_path / "disabled.log"

    _run_with_logging_env(**{
        flag: "1",
        "ZEUSDB_LOG_LEVEL": "trace",
        "ZEUSDB_LOG_FORMAT": "json",
        "ZEUSDB_LOG_TARGET": "file",
        "ZEUSDB_LOG_FILE": str(log_file),
    })

    # Neither layer installed a writer, so nothing created the named file.
    assert not log_file.exists()
    assert list(tmp_path.glob("*")) == []

# ------------------------------------------------------------
# Test 92: a value outside the truthy set does not disable anything
# ------------------------------------------------------------
def test_disable_flag_requires_a_truthy_value(tmp_path):
    """The flag is set only for true, 1 or yes.

    ZEUSDB_DISABLE_AUTO_LOGGING=0 disables neither layer, so the file is
    written.
    """
    log_file = tmp_path / "still-on.log"

    _run_with_logging_env(
        ZEUSDB_DISABLE_AUTO_LOGGING="0",
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )

    assert log_file.exists()
    assert log_file.stat().st_size > 0


# The burst the drain tests measure.
#
# Each search emits a span enter, a span exit and three records between them at
# trace level, so one Python call produces five. The engine's thread writes one
# record per call to the operating system, so a producer at that ratio outruns
# it and the backlog grows for the whole run. That is what makes the loss large
# and the measurement deterministic rather than a race on the last line.
_BURST_SEARCHES = 2000
_BURST_WORKLOAD = f"""
import zeusdb_vector_database as zdb
v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=4)
idx.add({{'vectors': [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]}})
q = [0.1, 0.2, 0.3, 0.4]
for _ in range({_BURST_SEARCHES}):
    idx.search(q, top_k=1)
"""

# A hook at exit that runs after that of the package, and says whether the engine
# has the log file open then.
_CLOSE_AT_THE_END = """
import atexit
atexit.register(lambda: print(zdb._engine._close_log_file()))
"""


# ------------------------------------------------------------
# Test 104: the engine's log file is drained before the process exits
# ------------------------------------------------------------
def test_file_logging_is_drained_at_exit(tmp_path):
    """Everything queued reaches the file, not merely what the thread got to.

    The file target hands each formatted record to a thread over a queue and
    returns. A thread is killed at process exit wherever it happens to be, so a
    process that ends without the drain loses the whole backlog rather than a
    last line. Importing the module registers the drain with atexit.

    Counting the span enters against the span exits is what makes this
    self-checking. A truncated log has fewer of both than the number of
    searches, and its final record is an enter with no matching exit.

    The drain closes the file, so a close in a later hook gives False.
    """
    log_file = tmp_path / "zeus.log"

    stdout, _ = _run_script_with_logging_env(
        _CLOSE_AT_THE_END + _BURST_WORKLOAD,
        ZEUSDB_LOG_LEVEL="trace",
        ZEUSDB_LOG_FORMAT="human",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )

    text = log_file.read_text(encoding="utf-8", errors="ignore")
    assert text.count("search: enter") == _BURST_SEARCHES
    assert text.count("search: exit") == _BURST_SEARCHES
    assert stdout.split() == ["False"]

    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert "search: exit" in lines[-1], lines[-1]


# ------------------------------------------------------------
# Test 105: the drain is callable, and calling it twice is harmless
# ------------------------------------------------------------
_DRAIN_PROBE = IN_FULL + """
import atexit, json
before = atexit._ncallbacks()
import zeusdb_vector_database as zdb
after = atexit._ncallbacks()

v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=4)
idx.add({'vectors': [[0.1, 0.2, 0.3, 0.4]]})

print(json.dumps({
    'hooks_added_on_import': after - before,
    'first': in_full(zdb.shutdown_logging),
    'second': zdb.shutdown_logging(),
}))
"""


def test_shutdown_logging_drains_on_demand_and_is_idempotent(tmp_path):
    """The drain is exposed, not only wired to exit.

    It returns True when it closed a file, and False when there was none to
    close, which is the second call and a process that has no log file. The
    atexit hook drains the engine's file again at exit, so a second drain is
    harmless.
    """
    log_file = tmp_path / "zeus.log"

    stdout, _ = _run_script_with_logging_env(
        _DRAIN_PROBE,
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )

    result = json.loads(stdout.strip().splitlines()[-1])
    assert result["hooks_added_on_import"] >= 1
    assert result["first"] is True
    assert result["second"] is False

    # The records the probe emitted before its first call are on disk, which is
    # what the call is for.
    entries = _json_lines(log_file.read_text(encoding="utf-8", errors="ignore"))
    messages = [entry["fields"]["message"] for entry in entries]
    assert any("HNSW index created successfully" in m for m in messages)
    assert any("Vector addition completed" in m for m in messages)


# ------------------------------------------------------------
# The logging functions take their arguments' defaults
# ------------------------------------------------------------
def test_the_logging_functions_take_their_defaults(tmp_path):
    """`init_logging()` and `init_file_logging(log_dir)` are callable with the
    arguments they treat as optional left out, and each signature shows the
    defaults."""
    import inspect

    assert str(inspect.signature(zdb_signature("init_logging"))) == "(level=None)"
    assert (str(inspect.signature(zdb_signature("init_file_logging")))
            == "(log_dir, level=None, file_prefix=None)")
    for call in ("zdb.init_logging()",
                 f"zdb.init_file_logging({str(tmp_path / 'logs')!r})"):
        script = (
            "import zeusdb_vector_database as zdb\n"
            f"print({call})\n"
        )
        out, err = _run_script_with_logging_env(script, ZEUSDB_DISABLE_AUTO_LOGGING="1")
        assert out.strip().splitlines()[-1] == "True", (call, out, err)


def zdb_signature(name):
    import zeusdb_vector_database
    return getattr(zeusdb_vector_database, name)


# ------------------------------------------------------------
# An unrecognised level runs both layers at the default
# ------------------------------------------------------------
def test_an_unrecognised_level_runs_both_layers_at_the_default():
    """Where ZEUSDB_LOG_LEVEL names no level, both layers run at the
    environment's default. In production that is ERROR, so a warning the
    engine emits is not written."""
    script = r"""
import logging
import zeusdb_vector_database as zdb
print("python", logging.getLevelName(logging.getLogger("zeusdb.vector").getEffectiveLevel()))
index = zdb.VectorDatabase().create("hnsw", dim=2, indexed_fields=["cat"])
index.add({"ids": ["a"], "vectors": [[0.1, 0.2]], "metadatas": [{"cat": 1, "other": 2}]})
# A filter naming a field the index did not declare, which the engine warns
# of once.
index.search([0.1, 0.2], filter={"cat": 1, "other": 2})
"""
    out, err = _run_script_with_logging_env(
        script,
        ENVIRONMENT="production",
        ZEUSDB_LOG_LEVEL="loud",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="stderr",
    )
    assert "python ERROR" in out, out
    warnings = [entry for entry in _json_lines(err) if entry.get("level") == "WARN"]
    assert warnings == [], warnings

    # The same script at a level both layers know writes the warning, so the
    # silence above is the level's and not the workload's.
    out, err = _run_script_with_logging_env(
        script,
        ENVIRONMENT="production",
        ZEUSDB_LOG_LEVEL="warning",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="stderr",
    )
    assert any(entry.get("level") == "WARN" for entry in _json_lines(err)), err


# ------------------------------------------------------------
# err runs both layers at error
# ------------------------------------------------------------
@pytest.mark.parametrize("level", ["err", "ERR", " Err "])
def test_err_runs_both_layers_at_error(level):
    """Both halves of the level table read `err` as error, so the Python
    layer runs at ERROR and the engine writes no warning."""
    script = r"""
import logging
import zeusdb_vector_database as zdb
print("python", logging.getLevelName(logging.getLogger("zeusdb.vector").getEffectiveLevel()))
index = zdb.VectorDatabase().create("hnsw", dim=2, indexed_fields=["cat"])
index.add({"ids": ["a"], "vectors": [[0.1, 0.2]], "metadatas": [{"cat": 1, "other": 2}]})
# A filter naming a field the index did not declare, which the engine warns
# of once.
index.search([0.1, 0.2], filter={"cat": 1, "other": 2})
"""
    out, err = _run_script_with_logging_env(
        script,
        ENVIRONMENT="development",
        ZEUSDB_LOG_LEVEL=level,
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="stderr",
    )
    assert "python ERROR" in out, out
    warnings = [entry for entry in _json_lines(err) if entry.get("level") == "WARN"]
    assert warnings == [], warnings


# ------------------------------------------------------------
# off, none and silent run both layers at the default
# ------------------------------------------------------------
@pytest.mark.parametrize("value", ["off", "none", "silent"])
def test_off_none_and_silent_run_both_layers_at_the_default(value):
    """ZEUSDB_LOG_LEVEL of off, none or silent names no level the Python
    layer reads, so both layers run at the environment's default, which in
    development is WARNING, the import says so, and the engine writes its
    warning."""
    script = r"""
import logging
import zeusdb_vector_database as zdb
print("python", logging.getLevelName(logging.getLogger("zeusdb.vector").getEffectiveLevel()))
index = zdb.VectorDatabase().create("hnsw", dim=2, indexed_fields=["cat"])
index.add({"ids": ["a"], "vectors": [[0.1, 0.2]], "metadatas": [{"cat": 1, "other": 2}]})
# A filter naming a field the index did not declare, which the engine warns
# of once.
index.search([0.1, 0.2], filter={"cat": 1, "other": 2})
"""
    out, err = _run_script_with_logging_env(
        script, ENVIRONMENT="development", ZEUSDB_LOG_LEVEL=value, ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="stderr")
    assert "python WARNING" in out, out
    assert (f"Invalid ZEUSDB_LOG_LEVEL='{value}'. Valid levels: DEBUG, INFO, WARNING, "
            f"ERROR, CRITICAL, TRACE. Using default: WARNING") in err, err[-600:]
    assert any(entry["level"] == "WARN" for entry in _engine_records(err)), err[-600:]


# ------------------------------------------------------------
# A level that does not parse
# ------------------------------------------------------------
@pytest.mark.parametrize("call", ["init_logging", "init_file_logging"])
def test_a_level_that_does_not_parse_raises_value_error_and_logging_still_starts(tmp_path, call):
    """A level neither function can read raises ValueError naming it, before
    logging is set up, so a later call with a level it reads still sets it
    up."""
    script = rf"""
import zeusdb_vector_database as z
call = z.{call}
args = ({str(tmp_path / "logs")!r},) if "{call}" == "init_file_logging" else ()
try:
    call(*args, level="a=b=c")
except ValueError as error:
    print("refused", error)
print("then", call(*args, level="info"))
"""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k not in ("PYTEST_CURRENT_TEST", "RUST_LOG")}
    env["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = proc.stdout.decode("utf-8", errors="ignore").splitlines()
    assert len(lines) == 2, lines
    assert lines[0].startswith(
        f"refused {call}() takes a level such as 'info' or a filter such as "
        f"'zeusdb_vector_database=debug', and cannot read 'a=b=c': "), lines
    assert lines[0].endswith("."), lines
    assert lines[1] == "then True", lines


# ------------------------------------------------------------
# An empty RUST_LOG
# ------------------------------------------------------------
@pytest.mark.parametrize("value", ["", " "], ids=["empty", "space"])
@pytest.mark.parametrize("call", ["import", "init_logging", "init_file_logging"])
def test_an_empty_rust_log_counts_as_unset(tmp_path, call, value):
    """The engine runs at the level that ZEUSDB_LOG_LEVEL or the call gives
    where RUST_LOG is empty or holds a space alone, so a record at info is
    written."""
    script = "import zeusdb_vector_database as z\n"
    settings = {"ZEUSDB_LOG_LEVEL": "info", "ZEUSDB_LOG_FILE": "app.log"}
    if call != "import":
        script += {"init_logging": "z.init_logging('info')\n",
                   "init_file_logging": "z.init_file_logging('.', 'info', 'app.log')\n"}[call]
        settings = {"ZEUSDB_DISABLE_AUTO_LOGGING": "1"}
    script += "z.VectorDatabase().create('hnsw', dim=2)\n"
    code, out, err = _import_in(script, tmp_path, ENVIRONMENT="production", RUST_LOG=value,
                                **settings)
    assert code == 0 and err == "", err[-2000:]
    written = out + "".join(path.read_text(encoding="utf-8") for path in tmp_path.iterdir())
    assert "HNSW index created successfully" in written, written


@pytest.mark.parametrize("call", ["z.init_logging('')", "z.init_file_logging('.', '', 'app.log')"],
                         ids=["init_logging", "init_file_logging"])
def test_an_empty_level_counts_as_left_out(tmp_path, call):
    """A setup call with an empty level runs the engine at its default level,
    info, so a record at info is written."""
    script = f"import zeusdb_vector_database as z\nassert {call}\n" \
             "z.VectorDatabase().create('hnsw', dim=2)\n"
    code, out, err = _import_in(script, tmp_path, ENVIRONMENT="production",
                                ZEUSDB_DISABLE_AUTO_LOGGING="1")
    assert code == 0, err[-2000:]
    written = out + err + "".join(path.read_text(encoding="utf-8") for path in tmp_path.iterdir())
    assert "HNSW index created successfully" in written, written


# ------------------------------------------------------------
# A RUST_LOG that names a span or the value of a field
# ------------------------------------------------------------
_NAMED_SPANS = pytest.mark.parametrize("rust_log, sizes", [
    ("[search_batch]=debug", [2, 7]),
    ("[{batch_size=7}]=debug", [7]),
    ("warn,[search_batch{batch_size=2}]=debug", [2]),
    ("warn, [search_batch]=debug ", [2, 7]),
])

_SEARCH_FOR_TWO_AND_SEVEN = """
import os, signal, threading
import numpy as np
from zeusdb_vector_database import VectorDatabase
index = VectorDatabase().create("hnsw", dim=8, expected_size=20)
index.add({"ids": list("abcdefgh"), "embeddings": np.eye(8, dtype=np.float32)})

def search(top_k, times=1):
    for _ in range(times):
        for rows in (2, 7):
            index.search(np.eye(8, dtype=np.float32)[:rows], top_k=top_k)
"""


def _named_searches(script, cwd, rust_log):
    """Run `script` with `rust_log`, and return the `batch_size` and the `top_k`
    of each search that its records say is complete. Every record is of such a
    search."""
    code, out, err = _import_in(_SEARCH_FOR_TWO_AND_SEVEN + script, cwd, RUST_LOG=rust_log,
                                ZEUSDB_LOG_TARGET="stdout", ZEUSDB_LOG_FORMAT="json")
    assert code == 0, err[-2000:]
    records = [json.loads(line) for line in out.splitlines()]
    assert {record["span"]["name"] for record in records} == {"search_batch"}, records[:3]
    return sorted((record["span"]["batch_size"], record["span"]["top_k"]) for record in records
                  if record["fields"].get("operation") == "batch_search_complete")


@_NAMED_SPANS
def test_a_filter_that_names_a_span_or_a_value_writes_the_records_inside_it(tmp_path, rust_log, sizes):
    """Four threads search at once for two vectors and for seven. Each search
    that the filter names writes its records, and no other search writes one."""
    completed = _named_searches("""
search(1)
threads = [threading.Thread(target=search, args=(2, 5)) for _ in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
""", tmp_path, rust_log)
    assert completed == sorted((size, top_k) for size in sizes for top_k in [1] + [2] * 20)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@_NAMED_SPANS
def test_a_forked_child_writes_the_records_that_its_parents_filter_names(tmp_path, rust_log, sizes):
    """A program, its child and the child of that one each search for two
    vectors and for seven. Each of the three writes the records of the searches
    that the filter names, and no others."""
    completed = _named_searches("""
search(1)
for top_k in (2, 3):
    child = os.fork()
    if child:
        code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
        search(top_k + 3)
        os._exit(code)
    signal.alarm(20)
    search(top_k)
os._exit(0)
""", tmp_path, rust_log)
    assert completed == sorted((size, top_k) for size in sizes for top_k in (1, 2, 3, 5, 6))


def test_the_threads_of_a_batch_search_are_inside_the_span_that_the_filter_takes(tmp_path):
    """The filter takes the span of search() and not the one of its batch. A
    search for two vectors runs on the thread of its call, and one for seven on
    several. Each call enters the span and leaves it once, and so does each
    vector of the seven."""
    code, out, err = _import_in(_SEARCH_FOR_TWO_AND_SEVEN + "search(1)\n", tmp_path,
                                RUST_LOG="zeusdb_vector_database=debug,"
                                         "zeusdb_vector_database::hnsw_index::search=warn",
                                ZEUSDB_LOG_TARGET="stdout", ZEUSDB_LOG_FORMAT="human")
    assert code == 0, err[-2000:]
    steps = [span[2] for span in map(_SPAN_LINE.match, out.splitlines()) if span and span[1] == "search"]
    assert sorted(steps) == ["enter"] * 9 + ["exit"] * 9, out


_SPACES_IN_TURN = """
import os, signal, sys
from zeusdb_vector_database import VectorDatabase

def create(step):
    os.write(1, step)
    for space in ("cosine", "l2", "l1"):
        VectorDatabase().create("hnsw", dim=4, space=space, expected_size=10)
"""

_PATTERNS = pytest.mark.parametrize("rust_log, spaces", [
    ("[{space=cos.*}]=debug", ["cosine"]),
    ("warn,[build{space=l[12]}]=debug", ["l2", "l1"]),
    ("[{space=c.s}]=debug", []),
    ("[{space=co(s}]=debug,[{space=.*2}]=debug", ["l2"]),
    ("warn, [{space=\u00e9|l2}]=debug,[{space=\u00e9|l1}]=debug", ["l2", "l1"]),
])


def _records_by_step(script, cwd, rust_log):
    """Run `script` with `rust_log`. Return the space, the level, the message and
    the fields of each record, by the step that it was made in."""
    code, out, err = _import_in(_SPACES_IN_TURN + script, cwd, RUST_LOG=rust_log,
                                ZEUSDB_LOG_TARGET="stdout", ZEUSDB_LOG_FORMAT="json")
    assert code == 0, err[-2000:]
    steps = []
    for line in out.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            steps[-1].append((record["span"]["space"], record["level"], record["target"],
                              {name: value for name, value in record["fields"].items() if "duration" not in name}))
        else:
            steps.append([])
    return steps


@_PATTERNS
def test_a_filter_that_names_a_pattern_writes_the_records_of_the_values_it_matches(tmp_path, rust_log, spaces):
    """A pattern matches a text where a match of it ends the text. A part of the
    filter whose pattern does not parse is left out."""
    [records] = _records_by_step("create(b'made\\n')", tmp_path, rust_log)
    assert list(dict.fromkeys(space for space, *_ in records)) == spaces


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@_PATTERNS
def test_a_forked_child_writes_the_records_that_a_pattern_of_its_parents_filter_takes(tmp_path, rust_log, spaces):
    """A program, its child and the child of that one each create an index for
    every space. The three write the same records."""
    first, second, third = _records_by_step("""
create(b"first\\n")
for step in (b"second\\n", b"third\\n"):
    child = os.fork()
    if child:
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
    signal.alarm(20)
    create(step)
""", tmp_path, rust_log)
    assert first == second == third
    assert list(dict.fromkeys(space for space, *_ in first)) == spaces


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("rust_log", ["[add]=debug", "[{overwrite=true}]=debug"])
def test_a_child_forked_inside_a_call_writes_the_records_that_the_filter_names_there(tmp_path, rust_log):
    """A tokenizer forks while add() runs, and both processes go back into that
    call. The filter names its span, and the child writes the same records of the
    rest of the call as its parent does."""
    code, out, err = _import_in("""
import os, signal
import numpy as np
from zeusdb_vector_database import VectorDatabase
child = None

def words(text):
    global child
    if child is None:
        child = os.fork()
        if child:
            code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
            os.write(1, b'"the parent goes on"\\n')
            assert code == 0
        else:
            signal.alarm(20)
            os.write(1, b'"the child goes on"\\n')
    return text.split()

index = VectorDatabase().create("hnsw", dim=2, expected_size=10, sparse={"tokenizer": words})
index.add({"ids": ["a"], "embeddings": np.eye(2, dtype=np.float32)[:1], "texts": ["one"]})
os._exit(0)
""", tmp_path, RUST_LOG=rust_log, ZEUSDB_LOG_TARGET="stdout", ZEUSDB_LOG_FORMAT="json")
    assert code == 0, err[-2000:]
    lines = [json.loads(line) for line in out.splitlines()]
    child, parent = lines.index("the child goes on"), lines.index("the parent goes on")
    of_child, of_parent = ([(record["span"]["name"], record["fields"].get("operation")) for record in some]
                           for some in (lines[child + 1:parent], lines[parent + 1:]))
    assert of_child == of_parent
    assert {name for name, _ in of_parent} == {"add"}


# ------------------------------------------------------------
# A filter in each of the places that take one
# ------------------------------------------------------------
_TAKES_A_FILTER = pytest.mark.parametrize("call, place", [
    ("import", "RUST_LOG"), ("init_logging", "RUST_LOG"), ("init_logging", "level"),
    ("init_file_logging", "RUST_LOG"), ("init_file_logging", "level"),
])


def _create_with_a_filter(cwd, call, place, text):
    """Set logging up by `call` with the filter `text` in `place`, and create an
    index. Return the message of a ValueError that the setup raises, the
    engine's records, and the lines on stderr."""
    script = f"""
import json
import zeusdb_vector_database as z
call, place, text = {call!r}, {place!r}, {ascii(text)}
args = (".",) if call == "init_file_logging" else ()
try:
    if call != "import":
        getattr(z, call)(*args, level=text if place == "level" else "error")
except ValueError as error:
    print("refused", json.dumps(str(error)))
z.VectorDatabase().create("hnsw", dim=2, expected_size=10)
"""
    settings = {"ZEUSDB_LOG_TARGET": "stdout", "ZEUSDB_LOG_FORMAT": "json", "PYTHONUTF8": "1"}
    if call != "import":
        settings["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"
    if place == "RUST_LOG":
        settings["RUST_LOG"] = text
    code, out, err = _import_in(script, cwd, **settings)
    assert code == 0, ascii(err[-2000:])
    refused = [json.loads(line.removeprefix("refused ")) for line in out.splitlines()
               if line.startswith("refused ")]
    written = out + "".join(path.read_text(encoding="utf-8") for path in cwd.iterdir())
    return refused, _engine_records(written), err.splitlines()


@_TAKES_A_FILTER
def test_a_filter_is_read_without_the_space_around_each_part(tmp_path, call, place):
    """The spaces at the ends of a part are not read, and a part that holds nothing
    else has no effect. The records inside the span that one part names are
    written."""
    refused, records, err = _create_with_a_filter(
        tmp_path, call, place, "error, \u00e9=debug, [{space=\u00e9|cosine}]=debug ,")
    assert refused == [] and err == []
    assert {record["span"]["space"] for record in records} == {"cosine"}


@_TAKES_A_FILTER
def test_a_part_of_a_filter_that_does_not_parse_is_named(tmp_path, call, place):
    """The import names the part on stderr and uses the others. A setup call raises
    ValueError for its level, and uses its level in place of such a RUST_LOG."""
    text = "info, \u00e9=loud"
    refused, records, err = _create_with_a_filter(tmp_path, call, place, text)
    if call == "import":
        assert len(err) == 1 and re.match("ignoring `[^ ]+=loud`: ", err[0]), ascii(err)
        assert records and refused == []
    else:
        assert records == [] and err == []
        assert len(refused) == (place == "level")
        assert all(f"cannot read '{text}': " in message for message in refused), refused


def test_the_import_uses_the_rest_of_a_filter_where_stderr_takes_no_line(tmp_path):
    """The reader of the pipe at stderr is gone, so the line that names a part of
    RUST_LOG cannot be written."""
    script = """
import os
reads, writes = os.pipe()
os.dup2(writes, 2)
os.close(reads)
import zeusdb_vector_database as z
z.VectorDatabase().create("hnsw", dim=2)
"""
    code, out, _ = _import_in(script, tmp_path, RUST_LOG="a=b=c,info", ZEUSDB_LOG_TARGET="stdout")
    assert code == 0 and "HNSW index created successfully" in out, out


# ------------------------------------------------------------
# A folder or a log file init_file_logging() cannot use
# ------------------------------------------------------------
def _stdout_with_auto_logging_off(script):
    """The stdout of `script` run in a fresh interpreter with every ZEUSDB_
    setting and RUST_LOG removed and the automatic setup off."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k not in ("PYTEST_CURRENT_TEST", "RUST_LOG")}
    env["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"
    proc = subprocess.run([sys.executable, "-c", ends_in_full(script)], env=env, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.stdout.decode("utf-8", errors="ignore")


def test_init_file_logging_raises_os_error_for_a_folder_it_cannot_make(tmp_path):
    """A folder init_file_logging() cannot make, being one under a file,
    raises OSError naming it and leaves the one setup unused, so a later
    call with a folder it can make sets logging up."""
    blocker = tmp_path / "a-file"
    blocker.write_text("", encoding="utf-8")
    folder = blocker / "logs"
    script = rf"""
import zeusdb_vector_database as z
try:
    z.init_file_logging({str(folder)!r})
    print("returned")
except OSError as error:
    print("refused", error)
print("then", z.init_file_logging({str(tmp_path / "logs")!r}))
"""
    lines = _stdout_with_auto_logging_off(script).splitlines()
    assert len(lines) == 2, lines
    assert lines[0].startswith(
        f"refused init_file_logging() cannot make the folder {folder}: "), lines
    assert lines[0].endswith("."), lines
    assert lines[1] == "then True", lines


def test_init_file_logging_raises_os_error_for_a_log_file_it_cannot_open(tmp_path):
    """A log file init_file_logging() cannot open, being one whose name
    holds a NUL character, raises OSError naming the folder rather than a
    panic, and leaves the one setup unused, so a later call sets logging
    up."""
    script = rf"""
import zeusdb_vector_database as z
try:
    z.init_file_logging({str(tmp_path)!r}, file_prefix="bad" + chr(0) + "name")
    print("returned")
except OSError as error:
    print("refused", error)
print("then", z.init_file_logging({str(tmp_path)!r}))
"""
    lines = _stdout_with_auto_logging_off(script).splitlines()
    assert len(lines) == 2, lines
    assert lines[0].startswith(
        f"refused init_file_logging() cannot open a log file in {tmp_path}: "), lines
    assert lines[0].endswith("."), lines
    assert lines[1] == "then True", lines


def test_init_logging_reads_the_python_level_name_warning():
    """init_logging(level="warning") runs the engine at warn, as the name
    reads in ZEUSDB_LOG_LEVEL, so a warning the engine emits is written and
    a record at info is not."""
    script = r"""
import numpy as np
import zeusdb_vector_database as z
z.init_logging(level="warning")
index = z.VectorDatabase().create("hnsw", dim=2, expected_size=1)
index.add({"ids": ["a", "b", "c"], "embeddings": np.ones((3, 2), dtype=np.float32)})
"""
    out = _stdout_with_auto_logging_off(script)
    assert "expected_size_exceeded" in out, out[-400:]
    assert "Vector addition completed" not in out, out[-400:]


@pytest.mark.parametrize("name", [
    "",
    pytest.param("bad<name.log", marks=pytest.mark.skipif(
        os.name != "nt", reason="a file name holding '<' opens on POSIX")),
], ids=["a-folder", "a-name-windows-refuses"])
def test_the_package_imports_where_the_engine_cannot_open_the_log_file(tmp_path, name):
    """ZEUSDB_LOG_FILE naming a file the engine cannot open, such as a
    folder, sends the engine's records to stderr at import, as a folder it
    cannot make does, rather than failing the import."""
    target = str(tmp_path / name) if name else str(tmp_path)
    out, err = _run_script_with_logging_env(
        "import zeusdb_vector_database as z\nprint('imported')\n",
        ZEUSDB_LOG_TARGET="file", ZEUSDB_LOG_FILE=target)
    assert out.strip().splitlines()[-1] == "imported", (out, err[-400:])


# ------------------------------------------------------------
# A word that names no level
# ------------------------------------------------------------
@pytest.mark.parametrize("level", ["verbose", "warnin"])
@pytest.mark.parametrize("call", ["init_logging", "init_file_logging"])
def test_a_word_that_names_no_level_raises_value_error_and_logging_still_starts(tmp_path, call,
                                                                               level):
    """A level that is one word naming no level, such as a misspelt one,
    raises ValueError naming it before logging is set up, so a later call
    with a level it reads still sets it up."""
    script = rf"""
import zeusdb_vector_database as z
call = z.{call}
args = ({str(tmp_path / "logs")!r},) if "{call}" == "init_file_logging" else ()
try:
    print("returned", call(*args, level={level!r}))
except ValueError as error:
    print("refused", error)
print("then", call(*args, level="info"))
"""
    lines = _stdout_with_auto_logging_off(script).splitlines()
    assert lines == [
        f"refused {call}() takes a level such as 'info' or a filter such as "
        f"'zeusdb_vector_database=debug', and cannot read '{level}': it names no level.",
        "then True"], lines


def test_a_filter_naming_the_engine_alone_is_read():
    """A level that names the engine's own target is a filter of it at
    every level, so the engine's records at info are written."""
    script = r"""
import numpy as np
import zeusdb_vector_database as z
print("returned", z.init_logging(level="zeusdb_vector_database"))
index = z.VectorDatabase().create("hnsw", dim=2, expected_size=10)
index.add({"ids": ["a"], "embeddings": np.ones((1, 2), dtype=np.float32)})
"""
    out = _stdout_with_auto_logging_off(script)
    assert "returned True" in out.splitlines(), out[-400:]
    assert "Vector addition completed" in out, out[-400:]


# ------------------------------------------------------------
# A level name in a filter is that level
# ------------------------------------------------------------
@pytest.mark.parametrize("level,written", [
    ("warning,rayon=debug", {"WARN", "ERROR"}),
    ("rayon=debug,WARNING", {"WARN", "ERROR"}),
    ("rayon=debug, warn", {"WARN", "ERROR"}),
    ("critical,rayon=debug", {"ERROR"}),
    ("rayon=debug, info", {"INFO", "WARN", "ERROR"}),
])
@pytest.mark.parametrize("call", ["init_logging", "init_file_logging"])
def test_a_level_name_in_a_filter_is_that_level(tmp_path, call, level, written):
    """A piece of a filter between its commas that is a level name
    ZEUSDB_LOG_LEVEL reads, such as Python's warning, is that level,
    whatever its case and the space around it, so the engine writes its
    records at that level and above."""
    logs = tmp_path / "logs"
    script = rf"""
import numpy as np
import zeusdb_vector_database as z
call = z.{call}
args = ({str(logs)!r},) if "{call}" == "init_file_logging" else ()
print("returned", call(*args, level={level!r}))
index = z.VectorDatabase().create("hnsw", dim=2, expected_size=1)
index.add({{"ids": ["a", "b", "c"], "embeddings": np.ones((3, 2), dtype=np.float32)}})
try:
    index.add(None)
except ValueError:
    pass
"""
    out = _stdout_with_auto_logging_off(script)
    assert "returned True" in out.splitlines(), out[-400:]
    if call == "init_file_logging":
        out = "".join(path.read_text(encoding="utf-8", errors="ignore")
                      for path in logs.iterdir())
    assert {record["level"] for record in _engine_records(out)} == written, out[-600:]


# ------------------------------------------------------------
# A log file the engine cannot open is warned of
# ------------------------------------------------------------
def _engine_records(text):
    """The engine's JSON records in `text`, being those that carry
    `fields`."""
    return [entry for entry in _json_lines(text) if "fields" in entry]


def test_the_engine_warns_where_it_cannot_open_the_log_file(tmp_path):
    """Where ZEUSDB_LOG_FILE names a file the engine cannot open, being a
    folder, the engine writes its records to stderr, writes no record saying
    it writes the file, and warns, naming the file, the cause and stderr."""
    out, err = _run_script_with_logging_env(
        "import zeusdb_vector_database as z\nprint('imported')\n",
        ENVIRONMENT="development", ZEUSDB_LOG_TARGET="file", ZEUSDB_LOG_FILE=str(tmp_path),
        ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json")
    assert out.strip() == "imported", (out, err[-400:])
    records = _engine_records(err)
    messages = [record["fields"].get("message", "") for record in records]
    assert "ZeusDB file logging writing to resolved path" not in messages, messages
    warned = [record["fields"] for record in records if record["level"] == "WARN"
              and record["fields"].get("operation") == "logging_init_file"]
    assert len(warned) == 1, messages
    assert os.path.samefile(warned[0]["log_file"].removeprefix("\\\\?\\"), tmp_path), warned
    assert warned[0]["message"] == (
        "ZeusDB file logging cannot open the resolved path, so the engine's records go to "
        "stderr. Set ZEUSDB_LOG_FILE to a file this process can write"), warned
    assert warned[0]["error"], warned


_REFUSE_NONE = r"""
import zeusdb_vector_database as z
index = z.VectorDatabase().create("hnsw", dim=2, expected_size=10)
try:
    index.add(None)
except ValueError:
    print("refused")
"""


def test_in_production_a_log_file_neither_layer_can_open_sends_errors_to_stderr(tmp_path):
    """At the production default, where ZEUSDB_LOG_FILE names a file neither
    layer can open, being one under a file, the import succeeds, the Python
    layer writes its error to stderr, and the engine writes its records at
    ERROR to stderr as JSON and no warning of the file, which it writes at
    WARN. Nothing is made."""
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    log_file = blocker / "app.log"
    out, err = _run_script_with_logging_env(
        _REFUSE_NONE, ENVIRONMENT="production", ZEUSDB_LOG_FILE=str(log_file))
    assert out.strip() == "refused", (out, err[-400:])
    python = [entry for entry in _json_lines(err) if entry.get("logger") == "zeusdb.vector"]
    assert [entry["level"] for entry in python] == ["ERROR"], err[-600:]
    assert python[0]["message"].startswith(f"Could not create log file '{log_file}': "), python
    engine = _engine_records(err)
    assert engine and {entry["level"] for entry in engine} == {"ERROR"}, err[-600:]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["blocker"]


# ------------------------------------------------------------
# An unrecognised ZEUSDB_LOG_FORMAT runs the engine at the default
# ------------------------------------------------------------
_CREATE = r"""
import zeusdb_vector_database as z
z.VectorDatabase().create("hnsw", dim=2, expected_size=10)
print("created")
"""


def test_an_unrecognised_format_runs_the_engine_at_the_default_it_names(tmp_path):
    """Where ZEUSDB_LOG_FORMAT is unrecognized, the import says it uses the
    environment's default, and the engine writes that format to the target
    named: JSON to stderr in production, and human records to the file
    ZEUSDB_LOG_FILE names in development."""
    out, err = _run_script_with_logging_env(
        _CREATE, ENVIRONMENT="production", ZEUSDB_LOG_FORMAT="xml", ZEUSDB_LOG_LEVEL="info",
        ZEUSDB_LOG_TARGET="stderr")
    assert out.strip() == "created", (out, err[-400:])
    messages = [record["fields"].get("message") for record in _engine_records(err)]
    assert "HNSW index created successfully" in messages, err[-600:]

    log_file = tmp_path / "engine.log"
    out, err = _run_script_with_logging_env(
        _CREATE, ENVIRONMENT="development", ZEUSDB_LOG_FORMAT="xml", ZEUSDB_LOG_LEVEL="info",
        ZEUSDB_LOG_TARGET="file", ZEUSDB_LOG_FILE=str(log_file))
    assert out.strip() == "created", (out, err[-400:])
    assert "Using default: human" in err, err[-600:]
    assert "HNSW index created successfully" not in err, err[-600:]
    written = log_file.read_text(encoding="utf-8", errors="ignore")
    assert "HNSW index created successfully" in written, written[-600:]


# ------------------------------------------------------------
# An unrecognised ZEUSDB_LOG_TARGET runs the engine at the default target
# ------------------------------------------------------------
@pytest.mark.parametrize("target", ["bogus", " stdout", "STDERRR", ""])
def test_an_unrecognised_target_runs_the_engine_at_the_default_it_names(tmp_path, target):
    """Where ZEUSDB_LOG_TARGET is unrecognized or empty, the target is its
    default, stderr where no log file is set and the file where one is, and
    the import says so for a value that is not empty, and the engine writes
    the format ZEUSDB_LOG_FORMAT names to that target, in development and at
    the production default."""
    words = (f"Invalid ZEUSDB_LOG_TARGET='{target}'. Valid targets: stdout, stderr, "
             f"file. Using default: ")
    out, err = _run_script_with_logging_env(
        _CREATE, ENVIRONMENT="development", ZEUSDB_LOG_FORMAT="json", ZEUSDB_LOG_LEVEL="info",
        ZEUSDB_LOG_TARGET=target)
    assert out.strip() == "created", (out, err[-400:])
    messages = [record["fields"].get("message") for record in _engine_records(err)]
    assert "HNSW index created successfully" in messages, err[-600:]
    assert (words + "stderr" in err) == bool(target), err[-600:]

    log_file = tmp_path / "engine.log"
    out, err = _run_script_with_logging_env(
        _CREATE, ENVIRONMENT="development", ZEUSDB_LOG_FORMAT="json", ZEUSDB_LOG_LEVEL="info",
        ZEUSDB_LOG_TARGET=target, ZEUSDB_LOG_FILE=str(log_file))
    assert out.strip() == "created", (out, err[-400:])
    assert "HNSW index created successfully" not in err, err[-600:]
    written = log_file.read_text(encoding="utf-8", errors="ignore")
    messages = [record["fields"].get("message") for record in _engine_records(written)]
    assert "HNSW index created successfully" in messages, written[-600:]
    assert (words + "file" in err) == bool(target), err[-600:]

    out, err = _run_script_with_logging_env(
        _REFUSE_NONE, ENVIRONMENT="production", ZEUSDB_LOG_TARGET=target)
    assert out.strip() == "refused", (out, err[-400:])
    assert {record["level"] for record in _engine_records(err)} == {"ERROR"}, err[-600:]


# ------------------------------------------------------------
# The import where the working folder cannot be read
# ------------------------------------------------------------
_GONE = r"""
import os, sys
gone = sys.argv[1]
os.mkdir(gone)
os.chdir(gone)
os.rmdir(gone)
import zeusdb_vector_database
print("imported")
"""

_UNREADABLE = r"""
import os
def gone(*args):
    raise FileNotFoundError(2, "No such file or directory")
absolute = os.path.abspath
def abspath(path):
    if os.path.isabs(path):
        return absolute(path)
    gone()
os.getcwd = gone
os.path.abspath = abspath
import zeusdb_vector_database
print("imported")
"""


# The names other than ZEUSDB_* that set how a process logs.
_READ_FOR_LOGGING = {"ENVIRONMENT", "RUST_LOG", "PYTEST_CURRENT_TEST", "JUPYTER_SERVER_ROOT",
                     "JPY_PARENT_PID", "CI", "GITHUB_ACTIONS", "GITLAB_CI",
                     "KUBERNETES_SERVICE_HOST", "DOCKER_CONTAINER"}


def _import_in(script, cwd, *args, **overrides):
    """Run `script` as _run_in() does, and have its exit close the log file in
    full."""
    return _run_in(ends_in_full(script), cwd, *args, **overrides)


def _run_in(script, cwd, *args, **overrides):
    """Run `script` with `args` in a fresh interpreter in `cwd`, and return its
    exit code, stdout and stderr. Its environment is this process's without
    the names that set how a process logs, and with `overrides`."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k not in _READ_FOR_LOGGING}
    env.update(overrides)
    proc = subprocess.run([sys.executable, "-c", script, *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout, proc.stderr


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to remove a process's working folder")
def test_the_import_succeeds_where_the_working_folder_is_gone(tmp_path):
    """A fresh interpreter whose working folder has been removed imports the
    package with ZEUSDB_LOG_FILE a relative path, which names a file in a
    folder that is gone."""
    code, out, err = _import_in(_GONE, tmp_path, str(tmp_path / "gone"),
                                ZEUSDB_LOG_FILE="zeusdb-gone.log")
    assert code == 0 and out.strip() == "imported", err[-2000:]


def test_the_import_succeeds_where_the_working_folder_cannot_be_read(tmp_path):
    """Where the working folder is gone, POSIX's os.getcwd() raises
    FileNotFoundError, and so does os.path.abspath of a relative path, which
    reads it. A fresh interpreter in which both raise so, for a relative path
    alone, imports the package with ZEUSDB_LOG_FILE a relative path that the
    Python layer cannot open. This stands in for the removed folder on a
    system that refuses to remove one."""
    (tmp_path / "folder.log").mkdir()
    code, out, err = _import_in(_UNREADABLE, tmp_path, ZEUSDB_LOG_FILE="folder.log")
    assert code == 0 and out.strip() == "imported", err[-2000:]


# ------------------------------------------------------------
# A log file path that names a folder
# ------------------------------------------------------------
_CREATE_AND_DRAIN = IN_FULL + r"""
import zeusdb_vector_database as z
z.VectorDatabase().create("hnsw", dim=2, expected_size=10)
in_full(z.shutdown_logging)
print("created")
"""

_A_PATH_THAT_NAMES_A_FOLDER = [".", "..", "logs/", "logs/.", "logs/..", "a/b/..", "{tmp}/outdir/",
                               "{tmp}/deep/..", "{tmp}/existing", "{root}"]
if os.name == "nt":
    _A_PATH_THAT_NAMES_A_FOLDER.append("logs\\")


def _entries(folder):
    """Every file and folder under `folder`, as paths relative to it."""
    return sorted(os.path.relpath(os.path.join(here, name), folder)
                  for here, folders, files in os.walk(folder) for name in folders + files)


def _engine_warnings_of_the_log_file(records):
    """The fields of each warning the engine wrote of the file it could
    not open."""
    return [record["fields"] for record in records if record["level"] == "WARN"
            and record["fields"].get("operation") == "logging_init_file"]


@pytest.mark.parametrize("rotation", ["never", "daily"])
@pytest.mark.parametrize("value", _A_PATH_THAT_NAMES_A_FOLDER)
def test_a_log_file_path_that_names_a_folder_writes_no_file(tmp_path, value, rotation):
    """ZEUSDB_LOG_FILE naming a folder, being a path whose last part is
    empty, '.' or '..', a root or a folder that exists, names no file. Under
    either rotation neither layer makes or writes anything for it: the
    Python layer records that it could not create the log file, and the
    engine warns, naming that folder, and writes its records to stderr, each
    giving the cause that the path is a directory."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (tmp_path / "existing").mkdir()
    root = os.path.splitdrive(str(tmp_path))[0] + os.sep
    given = value.replace("{tmp}", str(tmp_path)).replace("{root}", root)
    before = _entries(tmp_path)
    code, out, err = _import_in(_CREATE_AND_DRAIN, cwd, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json",
                                ZEUSDB_LOG_FILE=given, ZEUSDB_LOG_ROTATION=rotation)
    assert code == 0 and out.strip() == "created", err[-2000:]
    assert _entries(tmp_path) == before
    records = _engine_records(err)
    warned = _engine_warnings_of_the_log_file(records)
    assert [fields["error"] for fields in warned] == ["is a directory"], err[-2000:]
    reported = warned[0]["log_file"].removeprefix("\\\\?\\")
    assert reported == given or os.path.samefile(reported, os.path.join(cwd, given)), warned
    messages = [record["fields"].get("message") for record in records]
    assert "HNSW index created successfully" in messages, err[-2000:]
    refused = (f"Could not create log file '{given}': "
               f"[Errno {errno.EISDIR}] {os.strerror(errno.EISDIR)}")
    python = [entry["message"] for entry in _json_lines(err) if "logger" in entry]
    assert any(message.startswith(refused) for message in python), python


@pytest.mark.parametrize("value", [".", "logs/", "logs/.."])
def test_the_engine_alone_writes_no_file_for_a_log_file_path_that_names_a_folder(tmp_path, value):
    """Where a handler on the root logger keeps the Python layer from
    attaching its own, the engine alone opens ZEUSDB_LOG_FILE, and a path
    that names a folder still makes and writes nothing: the engine warns
    and writes its records to stderr."""
    script = ("import logging\nlogging.getLogger().addHandler(logging.NullHandler())\n"
              + _CREATE_AND_DRAIN)
    code, out, err = _import_in(script, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json",
                                ZEUSDB_LOG_FILE=value)
    assert code == 0 and out.strip() == "created", err[-2000:]
    assert _entries(tmp_path) == []
    records = _engine_records(err)
    warned = _engine_warnings_of_the_log_file(records)
    assert [fields["error"] for fields in warned] == ["is a directory"], err[-2000:]
    messages = [record["fields"].get("message") for record in records]
    assert "HNSW index created successfully" in messages, err[-2000:]


def test_an_empty_log_file_path_is_read_as_unset(tmp_path):
    """An empty ZEUSDB_LOG_FILE is read as unset by both layers: the target
    stays stderr and nothing is written, and under ZEUSDB_LOG_TARGET=file
    the engine writes zeusdb.log in the working folder and the Python layer
    writes no file."""
    code, out, err = _import_in(_CREATE_AND_DRAIN, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="")
    assert code == 0 and out.strip() == "created", err[-2000:]
    assert "HNSW index created successfully" in err, err[-600:]
    assert _entries(tmp_path) == []
    code, out, err = _import_in(_CREATE_AND_DRAIN, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="",
                                ZEUSDB_LOG_TARGET="file")
    assert code == 0 and out.strip() == "created", err[-2000:]
    assert _entries(tmp_path) == ["zeusdb.log"]
    written = (tmp_path / "zeusdb.log").read_text(encoding="utf-8", errors="ignore")
    assert "HNSW index created successfully" in written, written[-600:]


def test_the_engine_writes_to_stderr_where_the_log_file_name_is_not_unicode(tmp_path):
    """Where the name in ZEUSDB_LOG_FILE is not Unicode, the engine warns of it
    and writes its records to stderr, and makes no file under another name."""
    name = "app\udcff.log"
    code, _, err = _import_in(_CREATE_AND_DRAIN, tmp_path, ENVIRONMENT="development",
                              ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE=name)
    assert code == 0, err[-2000:]
    assert "invalid filename" in err and "HNSW index created successfully" in err, err[-2000:]
    assert _entries(tmp_path) in ([], [name])


@pytest.mark.skipif(os.name == "nt", reason="Windows reads a backslash as a separator")
def test_a_log_file_path_ending_in_a_backslash_names_a_file_on_posix(tmp_path):
    """On Linux and macOS a backslash is part of a name, so a
    ZEUSDB_LOG_FILE that ends in one names a file in the working folder, and
    both layers write it."""
    code, out, err = _import_in(_CREATE_AND_DRAIN, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json",
                                ZEUSDB_LOG_FILE="logs\\")
    assert code == 0 and out.strip() == "created", err[-2000:]
    assert _entries(tmp_path) == ["logs\\"]
    written = (tmp_path / "logs\\").read_text(encoding="utf-8", errors="ignore")
    assert "HNSW index created successfully" in written, written[-600:]


# ------------------------------------------------------------
# The Python layer's JSON records where warnings are errors
# ------------------------------------------------------------
_JSON_RECORD_TIMES = r"""
import logging
import zeusdb_vector_database
logger = logging.getLogger("zeusdb.vector")
[formatter] = [handler.formatter for handler in logger.handlers]
for created in (0.0, 951782400.0, 1764224869.76739, 1764224869.9999996):
    record = logging.LogRecord("zeusdb.vector", logging.INFO, "script.py", 1, "a", None, None)
    record.created = created
    print(formatter.formatTime(record))
logger.warning("a record")
print("logged")
"""

# DeprecationWarning is an error where the Python layer's logging module
# raises it, and nowhere else, so no other library's warning reaches the test.
_AN_ERROR_IN_THE_LOGGING_MODULE = "error::DeprecationWarning:zeusdb_vector_database.logging_config"


def test_the_python_layer_writes_its_json_records_where_warnings_are_errors(tmp_path):
    """Where a DeprecationWarning raised in the Python layer's logging
    module is an error, its JSON formatter still writes each record, and the
    record's timestamp is its UTC time to the microsecond, followed by Z."""
    code, out, err = _import_in(_JSON_RECORD_TIMES, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json",
                                ZEUSDB_LOG_CONSOLE="true",
                                PYTHONWARNINGS=_AN_ERROR_IN_THE_LOGGING_MODULE)
    assert code == 0, err[-2000:]
    assert out.split() == ["1970-01-01T00:00:00.000000Z", "2000-02-29T00:00:00.000000Z",
                           "2025-11-27T06:27:49.767390Z", "2025-11-27T06:27:50.000000Z",
                           "logged"]
    assert "--- Logging error ---" not in err, err[-2000:]
    [record] = [entry for entry in _json_lines(err) if entry.get("logger") == "zeusdb.vector"]
    assert record["message"] == "a record"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", record["timestamp"])


_JSON_RECORD_FIELDS = r"""
import asyncio
import logging
import zeusdb_vector_database
logger = logging.getLogger("zeusdb.vector")
logger.warning("plain")
logger.warning("with a field", extra={"operation": "probe"})


async def main():
    logger.warning("in a task")


asyncio.run(main())
print("logged")
"""


def test_a_json_record_carries_the_fields_a_call_adds_and_no_other_attribute(tmp_path):
    """A JSON record of the Python layer holds its own keys and the fields a
    call adds through extra, and no other attribute of the log record, such
    as taskName, which every record holds from Python 3.12, a record logged
    inside a task among them."""
    code, out, err = _import_in(_JSON_RECORD_FIELDS, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json",
                                ZEUSDB_LOG_CONSOLE="true")
    assert code == 0 and out.strip() == "logged", err[-2000:]
    records = [entry for entry in _json_lines(err) if entry.get("logger") == "zeusdb.vector"]
    assert [record["message"] for record in records] == ["plain", "with a field", "in a task"]
    own = {"level", "logger", "message", "module", "function", "line", "timestamp",
           "timestamp_epoch"}
    assert [set(record) for record in records] == [own, own | {"operation"}, own], records


# ------------------------------------------------------------
# Record times the C library cannot convert
# ------------------------------------------------------------
_RECORD_TIMES_ON_EVERY_CLOCK = r"""
import logging, time
import zeusdb_vector_database
logger = logging.getLogger("zeusdb.vector")
[formatter] = [handler.formatter for handler in logger.handlers]
for created in (-1.0, -14182940.5, -1577923200.0, -11644473600.0, 95617584000.0, 253402300799.0):
    record = logging.LogRecord("zeusdb.vector", logging.INFO, "script.py", 1, "a", None, None)
    record.created = created
    try:
        local = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(created))
    except (OSError, OverflowError):
        local = "refused"
    print(formatter.formatTime(record, formatter.datefmt), local, sep="|")
record = logger.makeRecord("zeusdb.vector", logging.WARNING, "script.py", 1, "a record", None, None)
record.created = -14182940.5
logger.handle(record)
print("logged")
"""


@pytest.mark.parametrize("form, times, written", [
    ("json", ["1969-12-31T23:59:59.000000Z", "1969-07-20T20:17:39.500000Z",
              "1920-01-01T00:00:00.000000Z", "1601-01-01T00:00:00.000000Z",
              "5000-01-01T00:00:00.000000Z", "9999-12-31T23:59:59.000000Z"],
     '"timestamp":"{}"'),
    ("human", ["1969-12-31 23:59:59", "1969-07-20 20:17:39", "1920-01-01 00:00:00",
               "1601-01-01 00:00:00", "5000-01-01 00:00:00", "9999-12-31 23:59:59"],
     "{} - zeusdb.vector - WARNING - a record"),
], ids=["json", "human"])
def test_each_formatter_writes_a_record_time_the_c_library_cannot_convert(tmp_path, form, times,
                                                                        written):
    """Each formatter of the Python layer writes a record whose time is
    before 1970 or past the C library's last year, as Windows' library
    refuses both, on every system: the JSON one in UTC, and the human one in
    local time. That is the time that time.localtime() gives. Where it refuses
    the time, UTC is local time, through TZ=UTC0."""
    code, out, err = _import_in(_RECORD_TIMES_ON_EVERY_CLOCK, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT=form,
                                ZEUSDB_LOG_CONSOLE="true", TZ="UTC0")
    assert code == 0, err[-2000:]
    *lines, logged = out.splitlines()
    made, local = zip(*(line.split("|") for line in lines))
    if form == "human":
        times = [utc if text == "refused" else text for text, utc in zip(local, times)]
    assert (list(made), logged) == (times, "logged")
    assert "--- Logging error ---" not in err, err[-2000:]
    assert written.format(times[1]) in err, err[-2000:]


# ------------------------------------------------------------
# Python warnings after the import
# ------------------------------------------------------------
_WARNINGS = r"""
import warnings
shown, filters = warnings.showwarning, list(warnings.filters)
import zeusdb_vector_database as z
assert warnings.showwarning is shown and warnings.filters == filters
warnings.warn("of the program")
warnings.warn_explicit("of a library", UserWarning, "library.py", 1)
z.VectorDatabase().create("hnsw", dim=2, m=64, ef_construction=100)
"""


def test_a_warning_reaches_stderr_at_every_level_and_in_a_notebook(tmp_path):
    """The import leaves the showwarning and the filters of `warnings` as
    they are, so a warning of the program, of a library and of the package
    each reaches stderr, at every ZEUSDB_LOG_LEVEL and in a notebook."""
    levels = ("trace", "debug", "info", "warning", "error", "critical")
    for settings in ({}, {"JPY_PARENT_PID": "1"},
                     *({"ZEUSDB_LOG_LEVEL": level} for level in levels)):
        code, _, err = _import_in(_WARNINGS, tmp_path, **settings)
        assert code == 0, (settings, err[-2000:])
        assert err.count("UserWarning: ") == 3, (settings, err[-2000:])


# ------------------------------------------------------------
# The engine and get_logger() write one log file
# ------------------------------------------------------------
# A thread writes 501 records through get_logger(), the last one longer than a
# buffer, while the engine writes the records of 500 searches. Each record of
# the thread starts with the name the script is given.
_TWO_WRITERS = r"""
import sys, threading
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
index = z.VectorDatabase().create("hnsw", dim=2)
index.add({"vectors": [[0.1, 0.2]]})


def write():
    logger = get_logger("app")
    for number in range(500):
        logger.info("%s-%d-end", sys.argv[1], number)
    logger.info("%s-%s-end", sys.argv[1], "x" * 40000)


writer = threading.Thread(target=write)
writer.start()
for _ in range(500):
    index.search([0.1, 0.2], top_k=1)
writer.join()
"""


@pytest.mark.parametrize("form", ["json", "human"])
def test_every_record_of_the_engine_and_of_get_logger_is_whole_in_one_log_file(tmp_path, form):
    """Two processes write one log file, each with the engine and with
    get_logger() from a thread of its own, and every record is there once and
    whole, under either rotation."""
    record = {
        "json": r'\{"level":"INFO","logger":"zeusdb\.vector\.app","message":"([^"]*)-end",.*\}',
        "human": r"[\d-]{10} [\d:]{8} - zeusdb\.vector\.app - INFO - (.*)-end",
    }[form]
    engine = {"json": r'\{"timestamp":"[^"]*Z",.*\}', "human": r"[\d-]{10}T[\d:.]*Z +[A-Z]+ .*"}[form]
    expected = sorted(f"{name}-{number}" for name in ("one", "two")
                      for number in [*range(500), "x" * 40000])
    for rotation in ("never", "daily"):
        folder = tmp_path / rotation
        folder.mkdir()
        with ThreadPoolExecutor(2) as pool:
            runs = list(pool.map(lambda name: _import_in(
                _TWO_WRITERS, folder, name, ENVIRONMENT="development", ZEUSDB_LOG_LEVEL="debug",
                ZEUSDB_LOG_FORMAT=form, ZEUSDB_LOG_FILE="app.log", ZEUSDB_LOG_CONSOLE="false",
                ZEUSDB_LOG_ROTATION=rotation), ("one", "two")))
        assert [code for code, _, _ in runs] == [0, 0], runs[0][2][-2000:]
        lines = [line for path in folder.iterdir()
                 for line in path.read_text(encoding="utf-8").splitlines()]
        matches = [re.fullmatch(record, line) for line in lines]
        rest = [line for line, match in zip(lines, matches) if not match]
        partial = [line for line in rest if not re.fullmatch(engine, line)]
        assert partial == [], (rotation, len(partial), partial[0][:200])
        written = sorted(match.group(1) for match in matches if match)
        assert len(written) == len(expected) and written == expected, (rotation, len(written))
        assert sum("search_complete" in line for line in rest) == 1000, rotation


def test_a_record_of_get_logger_is_utf_8_in_the_log_file(tmp_path):
    """A record of get_logger() is in the log file as UTF-8 with a line feed
    after it, whatever encoding the locale has, and a character that UTF-8
    does not hold is there as its escape."""
    script = r"""
from zeusdb_vector_database.logging_config import get_logger
get_logger("app").error("caf\xe9 \u65e5\u672c \udc80")
"""
    code, _, err = _import_in(script, tmp_path, ENVIRONMENT="development",
                              ZEUSDB_LOG_FILE="app.log", ZEUSDB_LOG_CONSOLE="false",
                              PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="C")
    assert code == 0, err
    written = (tmp_path / "app.log").read_bytes()
    assert written.endswith(" - ERROR - café 日本 \\udc80\n".encode()), (written, err)


# ------------------------------------------------------------
# The fields of a record of get_logger()
# ------------------------------------------------------------
def _log_file_lines(script, cwd, form):
    """The lines of the log file that `script` writes through `logger`, a
    logger of get_logger() at info in the format `form`, with the engine's
    records on stdout."""
    code, _, err = _import_in(
        "from zeusdb_vector_database.logging_config import get_logger\n"
        "logger = get_logger('app')\n" + script, cwd, ENVIRONMENT="development",
        ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT=form, ZEUSDB_LOG_FILE="app.log",
        ZEUSDB_LOG_TARGET="stdout", ZEUSDB_LOG_CONSOLE="false")
    assert code == 0 and err == "", err[-2000:]
    return (cwd / "app.log").read_text(encoding="utf-8").splitlines()


def test_a_human_record_holds_each_field_after_its_message(tmp_path):
    """A human record holds each field that the call adds, as its name and
    its value in JSON, after the message and before a traceback, and on one
    line whatever the field holds. A record without a field ends with its
    message."""
    lines = _log_file_lines(r"""
logger.info("plain")
logger.info("completed", extra={"operation": "import", "duration_ms": 1.5, "batch": 7})
logger.info("lines", extra={"note": "one\ntwo", "a\nname": "caf\xe9"})
try:
    raise ValueError("a cause")
except ValueError:
    logger.exception("failed", extra={"batch": 7})
""", tmp_path, "human")
    assert [re.sub(r"^[\d-]{10} [\d:]{8} - ", "", line) for line in lines[:5]] == [
        "zeusdb.vector.app - INFO - plain",
        'zeusdb.vector.app - INFO - completed operation="import" duration_ms=1.5 batch=7',
        'zeusdb.vector.app - INFO - lines note="one\\ntwo" a\\nname="café"',
        "zeusdb.vector.app - ERROR - failed batch=7",
        "Traceback (most recent call last):"]
    assert lines[-1] == "ValueError: a cause", lines


@pytest.mark.parametrize("form", ["json", "human"])
def test_a_field_value_that_json_has_no_type_for_is_written_as_its_str(tmp_path, form):
    """A field whose value JSON has no type for is in the record as the str()
    of that value, also inside a list or a dict, and as a text that names its
    class where str() raises. A value that JSON holds is there as it is."""
    lines = _log_file_lines(r"""
import datetime, decimal, pathlib
import numpy as np


class Broken:
    def __str__(self):
        raise RuntimeError("no text")


loop = []
loop.append(loop)
for value in (
    pathlib.PurePosixPath("a/b"), datetime.datetime(2026, 1, 2), decimal.Decimal("1.50"), b"x",
    np.int64(3), {"inside": [decimal.Decimal("2"), 1]}, {(1, 2): "a"}, float("nan"),
    float("-inf"), loop, Broken(), "text", 1.5, None, [True, {"a": 1}],
):
    logger.info("a record", extra={"value": value})
""", tmp_path, form)
    if form == "json":
        values = [json.loads(line)["value"] for line in lines]
    else:
        values = [json.loads(line.partition(" value=")[2]) for line in lines]
    assert values == [
        "a/b", "2026-01-02 00:00:00", "1.50", "b'x'", "3", {"inside": ["2", 1]}, "{(1, 2): 'a'}",
        "nan", "-inf", "[[...]]", "<unprintable Broken object>", "text", 1.5, None,
        [True, {"a": 1}]]


def test_a_field_replaces_no_part_of_a_json_record(tmp_path):
    """A field whose name is that of a part of its JSON record has an
    underscore after the name, and one more where that is the name of another
    field, and the part stays."""
    lines = _log_file_lines(r"""
taken = ["level", "logger", "function", "line", "timestamp", "timestamp_epoch", "exception"]
logger.error("no traceback", extra={"exception": "mine"})
try:
    raise ValueError("a cause")
except ValueError:
    logger.exception("failed", extra={**dict.fromkeys(taken, "mine"), "line_": "also mine"})
""", tmp_path, "json")
    plain, failed = map(json.loads, lines)
    assert plain["exception"] == "mine" and "exception_" not in plain, plain
    assert (failed["level"], failed["logger"]) == ("ERROR", "zeusdb.vector.app"), failed
    assert (failed["function"], failed["line"]) == ("<module>", 9), failed
    assert re.fullmatch(r"[\d-]{10}T[\d:.]{15}Z", failed["timestamp"]), failed
    assert isinstance(failed["timestamp_epoch"], float), failed
    assert failed["exception"].endswith("ValueError: a cause"), failed
    own = {"message", "module", "level", "logger", "function", "line", "timestamp",
           "timestamp_epoch", "exception"}
    assert {name: value for name, value in failed.items() if name not in own} == {
        "level_": "mine", "logger_": "mine", "function_": "mine", "line__": "mine",
        "timestamp_": "mine", "timestamp_epoch_": "mine", "exception_": "mine",
        "line_": "also mine"}


def test_a_record_holds_the_stack_that_its_call_asks_for(tmp_path):
    """A record whose call sets stack_info holds the stack after the
    traceback in both formats, in a JSON record under stack_info. One whose
    call does not holds no stack and no such key."""
    script = r"""
try:
    raise ValueError("a cause")
except ValueError:
    logger.error("with both", exc_info=True, stack_info=True)
logger.error("with neither")
"""
    stack = ["Stack (most recent call last):", '  File "<string>", line 7, in <module>']
    human = _log_file_lines(script, tmp_path, "human")
    start = human.index(stack[0])
    assert human[start - 1:start + 2] == ["ValueError: a cause", *stack], human
    assert human.count(stack[0]) == 1 and human[-1].endswith(" - with neither"), human
    (tmp_path / "app.log").unlink()
    both, neither = map(json.loads, _log_file_lines(script, tmp_path, "json"))
    assert list(both)[-2:] == ["exception", "stack_info"], both
    assert both["stack_info"].splitlines()[:2] == stack, both
    assert "stack_info" not in neither, neither


# ------------------------------------------------------------
# Where a record of get_logger() goes
# ------------------------------------------------------------
_ENVIRONMENTS = {
    "production": {"ENVIRONMENT": "production"},
    "development": {"ENVIRONMENT": "development"},
    "testing": {"ENVIRONMENT": "testing"},
    "jupyter": {"JPY_PARENT_PID": "1"},
    "ci": {"CI": "true"},
}

_THREE_RECORDS = r"""
from zeusdb_vector_database.logging_config import get_logger
logger = get_logger("app")
logger.info("one")
logger.warning("two")
logger.error("three")
"""


@pytest.mark.parametrize("environment", _ENVIRONMENTS)
def test_a_record_goes_to_the_log_file_or_to_stderr_in_the_format_that_is_set(tmp_path,
                                                                            environment):
    """With the console off, each record of get_logger() at or above the
    level goes to the log file, and to stderr where no file is named or the
    file does not open, in the environment's format, whatever target the
    engine has."""
    def written(text):
        if environment == "production":
            return [(record["level"], record["message"]) for record in _json_lines(text)
                    if record.get("logger") == "zeusdb.vector.app"]
        return re.findall(r"(?m)zeusdb\.vector\.app - (\w+) - (\w+)$", text)

    every = [("INFO", "one"), ("WARNING", "two"), ("ERROR", "three")]
    for settings, on_stderr, in_the_file in (
        ({"ZEUSDB_LOG_TARGET": "file"}, every, []),
        ({"ZEUSDB_LOG_TARGET": "stdout", "ZEUSDB_LOG_FILE": "."}, every, []),
        ({"ZEUSDB_LOG_TARGET": "stderr", "ZEUSDB_LOG_FILE": "app.log"}, [], every),
    ):
        code, _, err = _import_in(_THREE_RECORDS, tmp_path, ZEUSDB_LOG_LEVEL="info",
                                  ZEUSDB_LOG_CONSOLE="false", **settings,
                                  **_ENVIRONMENTS[environment])
        assert code == 0, err[-2000:]
        assert written(err) == on_stderr, (settings, err[-2000:])
        log_file = tmp_path / "app.log"
        text = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        assert written(text) == in_the_file, (settings, text)


_ANOTHER_STDERR = r"""
import contextlib, io
from zeusdb_vector_database.logging_config import get_logger
logger = get_logger("app")
redirected, named = io.StringIO(), io.StringIO()
with contextlib.redirect_stderr(redirected):
    logger.warning("inside")
logger.warning("after")
(handler,) = get_logger().handlers
handler.setStream(named)
logger.warning("named")
with contextlib.redirect_stderr(redirected):
    logger.warning("still named")
for stream in (redirected, named):
    print([line.split(" - ")[-1] for line in stream.getvalue().splitlines()])
"""


def test_a_record_goes_to_what_sys_stderr_is_at_its_call(tmp_path):
    """A record of get_logger() goes to the stream that sys.stderr is at the
    call, and from a setStream() on to the stream that it names."""
    code, out, err = _import_in(_ANOTHER_STDERR, tmp_path, ENVIRONMENT="development")
    assert code == 0, err[-2000:]
    assert out.splitlines() == ["['inside']", "['named', 'still named']"], (out, err)
    assert re.findall(r"(?m) - (\w+)$", err) == ["after"], err


_HANDLER_OF_THE_CALLER = r"""
import importlib, logging, sys
logger = logging.getLogger(sys.argv[1])
own = logging.StreamHandler(sys.stdout)
logger.addHandler(own)
logger.setLevel(logging.INFO)
import zeusdb_vector_database
from zeusdb_vector_database import logging_config
logging_config.get_logger("app").info("after the import")
importlib.reload(logging_config)
importlib.reload(zeusdb_vector_database)
logging_config.get_logger("app").info("after a reload")
assert logger.handlers == [own] and logger.level == logging.INFO
"""


def test_a_record_goes_to_the_handler_that_the_caller_has_before_the_import(tmp_path):
    """Where the root logger, zeusdb or zeusdb.vector has a handler of the
    caller, the import and a reload leave the loggers as they are and add no
    handler, so a record of get_logger() goes to that handler alone, at its
    level."""
    for name in ("root", "zeusdb", "zeusdb.vector"):
        code, out, err = _import_in(_HANDLER_OF_THE_CALLER, tmp_path, name,
                                    ENVIRONMENT="development", ZEUSDB_LOG_LEVEL="error",
                                    ZEUSDB_LOG_FILE="app.log", ZEUSDB_LOG_TARGET="stderr")
        assert code == 0 and err == "", (name, out, err[-2000:])
        assert out.splitlines() == ["after the import", "after a reload"], (name, out)
        assert _entries(tmp_path) == [], name


# ------------------------------------------------------------
# The environment after the import
# ------------------------------------------------------------
_CHILD_ENVIRONMENT = r"""
import os, subprocess, sys
before = dict(os.environ)
import zeusdb_vector_database
assert dict(os.environ) == before, set(os.environ.items()) ^ set(before.items())
child = "import logging, zeusdb_vector_database; print(logging.getLogger('zeusdb.vector').level)"
subprocess.run([sys.executable, "-W", "ignore", "-c", child], check=True,
               env={**os.environ, "ENVIRONMENT": "production"})
"""


def test_the_import_writes_nothing_to_the_environment(tmp_path):
    """The import leaves os.environ as it is, where a setting is unset and
    where its value is unknown, so a program that the process starts takes
    its level from its own environment."""
    for settings in ({}, {"ZEUSDB_LOG_LEVEL": "loud", "ZEUSDB_LOG_FORMAT": "xml",
                          "ZEUSDB_LOG_TARGET": "printer"}):
        code, out, err = _import_in(_CHILD_ENVIRONMENT, tmp_path, ENVIRONMENT="development",
                                    **settings)
        assert code == 0 and out.strip() == str(logging.ERROR), (settings, out, err[-2000:])


# ------------------------------------------------------------
# The notice of an unknown setting
# ------------------------------------------------------------
_UNKNOWN_SETTINGS = {
    "ZEUSDB_DISABLE_AUTO_LOGGING": "maybe",
    "ZEUSDB_DISABLE_AUTOLOG": "on",
    "ZEUSDB_LOG_LEVEL": "loud",
    "ZEUSDB_LOG_FORMAT": "xml",
    "ZEUSDB_LOG_TARGET": "printer",
    "ZEUSDB_LOG_ROTATION": "hourly",
    "ZEUSDB_LOG_CONSOLE": "perhaps",
}

# The import is on line 5. An argument gives the root logger a handler first.
_IMPORT_AND_RELOAD = r"""
import importlib, logging, sys
if sys.argv[1:]:
    logging.getLogger().addHandler(logging.NullHandler())
import zeusdb_vector_database as z
importlib.reload(z)
"""


@pytest.mark.parametrize("environment, level, form, console", [
    ("production", "ERROR", "json", "false"),
    ("development", "WARNING", "human", "true"),
    ("testing", "CRITICAL", "human", "false"),
    ("jupyter", "INFO", "human", "true"),
    ("ci", "WARNING", "human", "true"),
])
def test_each_unknown_setting_gives_one_notice_in_every_environment(tmp_path, environment, level,
                                                                    form, console):
    """The import warns once of each variable whose value it does not know,
    naming the value and the default it uses, at the line that imports the
    package, in every environment and beside a handler of the caller, and a
    reload adds nothing. A value that is known or empty gives no warning, and
    no warning is in the log file."""
    flag = "Valid values: true/false, 1/0, yes/no. Using default: false"
    expected = [
        f"Invalid ZEUSDB_DISABLE_AUTO_LOGGING='maybe'. {flag}",
        f"Invalid ZEUSDB_DISABLE_AUTOLOG='on'. {flag}",
        "Invalid ZEUSDB_LOG_LEVEL='loud'. Valid levels: DEBUG, INFO, WARNING, ERROR, CRITICAL, "
        f"TRACE. Using default: {level}",
        f"Invalid ZEUSDB_LOG_FORMAT='xml'. Valid formats: human, json. Using default: {form}",
        "Invalid ZEUSDB_LOG_TARGET='printer'. Valid targets: stdout, stderr, file. Using "
        "default: file",
        "Invalid ZEUSDB_LOG_ROTATION='hourly'. Valid values: daily, never. Using default: never",
        "Invalid ZEUSDB_LOG_CONSOLE='perhaps'. Valid values: true/false, 1/0, yes/no, on/off. "
        f"Using default: {console}",
    ]
    for arguments in ([], ["handlers"]):
        code, _, err = _import_in(_IMPORT_AND_RELOAD, tmp_path, *arguments,
                                  ZEUSDB_LOG_FILE="app.log", **_UNKNOWN_SETTINGS,
                                  **_ENVIRONMENTS[environment])
        assert code == 0, err[-2000:]
        assert re.findall(r"(?m)^<string>:5: UserWarning: (.*)$", err) == expected, err[-3000:]
        assert err.count("Invalid ") == len(expected), err[-3000:]
    assert "Invalid" not in (tmp_path / "app.log").read_text(encoding="utf-8")

    known = {"ZEUSDB_DISABLE_AUTO_LOGGING": "off", "ZEUSDB_DISABLE_AUTOLOG": "",
             "ZEUSDB_LOG_LEVEL": " Warn ", "ZEUSDB_LOG_FORMAT": "JSON", "ZEUSDB_LOG_TARGET": "",
             "ZEUSDB_LOG_ROTATION": " Never ", "ZEUSDB_LOG_CONSOLE": "Off"}
    empty = dict.fromkeys([*_UNKNOWN_SETTINGS, "ZEUSDB_LOG_FILE"], "")
    for settings in (known, empty):
        code, _, err = _import_in(_IMPORT_AND_RELOAD, tmp_path, **settings,
                                  **_ENVIRONMENTS[environment])
        assert code == 0 and err == "", (settings, err[-2000:])


_REFUSED_IMPORT = r"""
import logging, os, warnings
warnings.simplefilter("error", UserWarning)
try:
    import zeusdb_vector_database
except UserWarning as notice:
    print(notice)
print(logging.getLogger("zeusdb.vector").handlers, os.listdir())
os.environ["ZEUSDB_LOG_LEVEL"] = "info"
import zeusdb_vector_database as z
print(z.is_logging_initialized(), logging.getLogger("zeusdb.vector").level)
z.VectorDatabase().create("hnsw", dim=2)
"""


def test_an_import_that_a_notice_ends_sets_nothing_up(tmp_path):
    """Where a warning is an error, the notice of an unknown setting ends the
    import with no handler added and no log file made, and a second import in
    the same process, with a level that is known, sets logging up."""
    code, out, err = _import_in(_REFUSED_IMPORT, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="loud", ZEUSDB_LOG_FILE="app.log")
    assert code == 0, err[-2000:]
    assert out.splitlines() == [
        "Invalid ZEUSDB_LOG_LEVEL='loud'. Valid levels: DEBUG, INFO, WARNING, ERROR, CRITICAL, "
        "TRACE. Using default: WARNING", "[] []", f"True {logging.INFO}"], out
    written = (tmp_path / "app.log").read_text(encoding="utf-8")
    assert "HNSW index created successfully" in written, written


# ------------------------------------------------------------
# The log file after shutdown_logging()
# ------------------------------------------------------------
_MOVE_AFTER_SHUTDOWN = IN_FULL + r"""
import os, time
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger


def open_alone(name):
    # With a share mode of 0, a file opens only where no handle of it is open.
    # Another program, such as a scanner, can have one for a moment.
    import _winapi
    for left in reversed(range(50)):
        try:
            return _winapi.CloseHandle(_winapi.CreateFile(
                name, _winapi.GENERIC_READ, 0, _winapi.NULL, _winapi.OPEN_EXISTING, 0,
                _winapi.NULL))
        except PermissionError:
            if not left:
                raise
            time.sleep(0.1)


z.VectorDatabase().create("hnsw", dim=2)
get_logger("app").warning("before")
print(in_full(z.shutdown_logging), z.shutdown_logging())
for name in os.listdir():
    if os.name == "nt":
        open_alone(name)
    elif os.path.isdir("/proc/self/fd"):
        opened = [os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd")]
        assert os.path.realpath(name) not in opened, opened
    os.replace(name, "moved-" + name)
sizes = {name: os.path.getsize(name) for name in os.listdir()}
get_logger("app").warning("after")
z.VectorDatabase().create("hnsw", dim=2)
assert {name: os.path.getsize(name) for name in os.listdir()} == sizes
for name in sizes:
    os.remove(name)
print(len(sizes))
"""


@pytest.mark.parametrize("target, rotation, files", [
    ("file", "never", 1), ("file", "daily", 2), ("stderr", "never", 1)])
def test_a_program_can_move_the_log_file_after_shutdown_logging(tmp_path, target, rotation,
                                                                files):
    """shutdown_logging() closes each file that the engine and get_logger()
    write, or the one that get_logger() alone writes, and gives True once, so
    the program can move and remove them. A later record goes to none of them
    and makes no new one. One of get_logger() goes to stderr, once, with the
    console off and with it on."""
    for console in ("false", "true"):
        code, out, err = _import_in(_MOVE_AFTER_SHUTDOWN, tmp_path, ENVIRONMENT="development",
                                    ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="app.log",
                                    ZEUSDB_LOG_TARGET=target, ZEUSDB_LOG_ROTATION=rotation,
                                    ZEUSDB_LOG_CONSOLE=console)
        assert code == 0 and out.split() == ["True", "False", str(files)], (out, err[-2000:])
        assert _entries(tmp_path) == []
        written = re.findall(r"(?m)^[\d-]{10} [\d:]{8} - zeusdb\.vector\.app - WARNING - (\w+)$",
                             err)
        assert written == (["before", "after"] if console == "true" else ["after"]), err[-2000:]


# The lock of a handler while another thread is at a record of get_logger(). It
# keeps the seconds that each call would wait for it.
_HELD_LOCK = r"""
class HeldLock:
    seconds = []

    def acquire(self, timeout):
        self.seconds.append(timeout)
        return False
"""


# The log file is a pipe that nobody reads, and the engine's records are more
# than it holds. An alarm ends a program that waits for good.
_LOG_TO_A_FULL_PIPE = _HELD_LOCK + r"""
import os, signal, sys
signal.alarm(60)
os.mkfifo("app.log")
reader = os.open("app.log", os.O_RDONLY | os.O_NONBLOCK)
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger


for dim in range(1, 1001):
    z.VectorDatabase().create("hnsw", dim=dim)
if sys.argv[1] != "exit":
    handler = get_logger().handlers[0]
    # No thread of a program has the ID 0.
    handler.lock, handler.stream.writer = HeldLock(), 0 if sys.argv[1] == "in a write" else None
    closed = any(z.shutdown_logging() for _ in range(100))
    print(closed, round(sum(HeldLock.seconds), 2), flush=True)
    os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo exists on POSIX alone")
@pytest.mark.parametrize("way, target, said", [
    ("exit", "file", ""), ("in a write", "file", "False 0"), ("in a write", "stderr", "False 1.0"),
    ("beside a write", "stderr", "False 30.0")])
def test_a_program_goes_on_where_its_log_file_takes_no_record(tmp_path, way, target, said):
    """Where the log file takes no record, such as a full pipe that nobody
    reads, a program ends, and any number of calls of shutdown_logging() cost
    one wait of a second, for the engine or for a write of get_logger(). A record
    of get_logger() that is not in a write costs one wait of 30 seconds. Each
    call returns False where a thread is at such a record, since none closes a
    file then."""
    code, out, err = _run_in(_LOG_TO_A_FULL_PIPE, tmp_path, way, ENVIRONMENT="production",
                             ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="app.log",
                             ZEUSDB_LOG_TARGET=target)
    assert code == 0, (out, err[-2000:])
    assert out.strip() == said, (out, err[-2000:])


# The log file is a pipe that holds fewer records than one call makes. A thread
# reads it from the first answer of shutdown_logging() on. An alarm ends a
# program that waits for good.
_READ_AFTER_THE_FIRST_ANSWER = r"""
import os, signal, threading
import numpy as np
signal.alarm(60)
os.mkfifo("app.log")
reads = os.open("app.log", os.O_RDONLY | os.O_NONBLOCK)
os.set_blocking(reads, True)
import zeusdb_vector_database as z
result = z.VectorDatabase().create("hnsw", dim=1).add(np.full((10_000, 1), np.nan))
assert z.shutdown_logging() is False
lines = []


def read():
    while part := os.read(reads, 65536):
        lines.append(part.count(b"\n"))


reader = threading.Thread(target=read)
reader.start()
while not z.shutdown_logging():
    pass
reader.join()
assert sum(lines) == result.total_errors == 10_000, (sum(lines), result.total_errors)
os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo exists on POSIX alone")
def test_shutdown_logging_returns_true_once_the_file_has_every_record(tmp_path):
    """shutdown_logging() returns False while records of the engine wait for a
    file that takes none, and True in the call after which the file has them
    all."""
    code, out, err = _import_in(_READ_AFTER_THE_FIRST_ANSWER, tmp_path, ENVIRONMENT="production",
                                ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_FILE="app.log")
    assert code == 0, (out, err[-2000:])


_CLOSE_BESIDE_A_WRITE = r"""
import threading
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
handler, holds, ends = get_logger().handlers[0], threading.Event(), threading.Event()


def write():
    with handler.lock:
        handler.stream.writer = threading.get_native_id()
        holds.set()
        ends.wait()
        handler.stream.writer = None


thread = threading.Thread(target=write)
thread.start()
holds.wait()
first = z.shutdown_logging()
ends.set()
thread.join()
print(first, z.shutdown_logging(), z.shutdown_logging())
"""


def test_shutdown_logging_returns_true_once_get_logger_has_closed_the_file(tmp_path):
    """shutdown_logging() returns False where the system holds a write of
    get_logger() for more than a second, though the engine has closed its handle,
    and True once after that write."""
    code, out, err = _import_in(_CLOSE_BESIDE_A_WRITE, tmp_path, ENVIRONMENT="production",
                                ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_FILE="app.log")
    assert code == 0 and out.split() == ["False", "True", "False"], (out, err[-2000:])


# A thread is in a write of get_logger(), by the ID that the file has for it. No
# thread of a program has the ID 0, and the thread that closes the file runs as it
# asks. The program says on stderr what the system tells of the thread.
_CLOSE_BESIDE_A_THREAD = _HELD_LOCK + r"""
import os, sys, threading
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import _engine, get_logger
handler = get_logger().handlers[0]
handler.lock = HeldLock()
handler.stream.writer = threading.get_native_id() if sys.argv[1] == "runs" else 0
print(handler.stream.writer, _engine._is_scheduled(handler.stream.writer), file=sys.stderr)
print(z.shutdown_logging(), round(sum(HeldLock.seconds), 2), flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("way, said", [("held", "False 1.0"), ("runs", "False 30.0")])
def test_shutdown_logging_counts_a_write_of_get_logger_that_the_system_holds(tmp_path, way, said):
    """One second of a write of get_logger() that the system holds ends the wait
    of shutdown_logging(). The time in which the thread of the write has a
    processor counts to 30 seconds."""
    code, out, err = _run_in(_CLOSE_BESIDE_A_THREAD, tmp_path, way, ENVIRONMENT="production",
                             ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_TARGET="stderr",
                             ZEUSDB_LOG_FILE="app.log")
    assert code == 0 and out.strip() == said, (out, err[-2000:])


# The log file is a pipe, and one record of get_logger() is more than it holds. The
# thread that reads the pipe starts after the first answer of shutdown_logging().
# An alarm ends a program that waits for good.
_CLOSE_BESIDE_A_FULL_PIPE = r"""
import os, signal, threading, time
signal.alarm(60)
os.mkfifo("app.log")
reads = os.open("app.log", os.O_RDONLY | os.O_NONBLOCK)
os.set_blocking(reads, True)
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
stream = get_logger().handlers[0].stream
writer = threading.Thread(target=get_logger("app").error, args=("x" * 1_000_000,))
writer.start()
while stream.writer is None:
    time.sleep(0.001)
first = z.shutdown_logging()
threading.Thread(target=lambda: [None for _ in iter(lambda: os.read(reads, 65536), b"")]).start()
writer.join()
print(first, stream.writer, z.shutdown_logging(), flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo exists on POSIX alone")
def test_shutdown_logging_gives_up_on_a_write_of_get_logger_that_the_system_holds(tmp_path):
    """A write of get_logger() is marked for as long as the system holds it.
    shutdown_logging() returns False then, after one second of it, and True
    after the write."""
    code, out, err = _import_in(_CLOSE_BESIDE_A_FULL_PIPE, tmp_path, ENVIRONMENT="production",
                                ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_TARGET="stderr",
                                ZEUSDB_LOG_FILE="app.log")
    assert code == 0 and out.split() == ["False", "None", "True"], (out, err[-2000:])


# A thread of the program reads the log file, which is a pipe. One call makes
# more records than the queue of the engine holds, and the thread can run only
# where the call releases the interpreter. An alarm ends a program that waits for
# good.
_LOG_TO_ITS_OWN_PIPE = IN_FULL + r"""
import os, signal, sys, threading
import numpy as np
os.mkfifo("app.log")
reads = os.open("app.log", os.O_RDONLY | os.O_NONBLOCK)
os.set_blocking(reads, True)
import zeusdb_vector_database as z
if sys.argv[1] == "child" and (child := os.fork()):
    in_full(z.shutdown_logging)
    os._exit(os.waitpid(child, 0)[1] != 0)
signal.alarm(60)
sys.setswitchinterval(1000)
lines = []


def read():
    while part := os.read(reads, 65536):
        lines.append(part.count(b"\n"))


index = z.VectorDatabase().create("hnsw", dim=1)
rows = np.full((3_000 if sys.argv[1] == "child" else 130_000, 1), np.nan)
reader = threading.Thread(target=read)
reader.start()
result = index.add(rows)
assert in_full(z.shutdown_logging)
reader.join()
assert sum(lines) == result.total_errors == len(rows), (sum(lines), result.total_errors)
os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo exists on POSIX alone")
@pytest.mark.parametrize("process", ["parent", "child"])
def test_each_record_is_in_a_log_file_that_a_thread_of_the_program_reads(tmp_path, process):
    """A record that waits for the log file waits with the interpreter
    released, in the process that queues its records and in a forked child."""
    code, out, err = _import_in(_LOG_TO_ITS_OWN_PIPE, tmp_path, process, ENVIRONMENT="production",
                                ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_FILE="app.log")
    assert code == 0, (out, err[-2000:])


_RELOAD = r"""
import importlib, sys
import zeusdb_vector_database
from zeusdb_vector_database import logging_config
for text in ("first", "second"):
    for name in sys.argv[1:]:
        importlib.reload(sys.modules[name])
    logging_config.get_logger("app").error(text)
    zeusdb_vector_database.shutdown_logging()
logging_config.get_logger("app").error("third")
"""


def test_a_record_is_written_once_after_a_reload(tmp_path):
    """A reload of the package, of logging_config or of both leaves one
    handler for each destination, before and after shutdown_logging(), which
    closes the log file after each of them. A reload of both sets the Python
    layer up again, so its records go to the log file until the next
    shutdown_logging()."""
    package, module = "zeusdb_vector_database", "zeusdb_vector_database.logging_config"
    every = ["first", "second", "third"]
    for reloaded, in_the_file in (([package], 1), ([module], 1), ([module, package], 2)):
        for console in ("false", "true"):
            code, _, err = _import_in(_RELOAD, tmp_path, *reloaded, ENVIRONMENT="development",
                                      ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_FILE="app.log",
                                      ZEUSDB_LOG_CONSOLE=console)
            assert code == 0, err[-2000:]
            log_file = tmp_path / "app.log"
            written = [re.findall(r"(?m) - zeusdb\.vector\.app - ERROR - (\w+)$", text)
                       for text in (log_file.read_text(encoding="utf-8"), err)]
            log_file.unlink()
            assert written == [every[:in_the_file],
                               every if console == "true" else every[in_the_file:]], (reloaded, err)


# ------------------------------------------------------------
# The log file in a worker of multiprocessing
# ------------------------------------------------------------
# A worker searches an index 300 times, and gives how many of the searches the
# log file holds, and how many of their records end past the size that the file
# has as the search returns. The process that starts it imports the package as
# well where the second argument is not "worker", and the worker sets logging
# up itself where that is "init". Where a search lasts a second, the engine can
# have given up on a write. Its record can come later then, and so can that of the
# next search. Each of the two then ends here once the file holds its record.
_WORKER = IN_FULL + r"""
import multiprocessing, os, re, sys
began = time.perf_counter()
method, way = sys.argv[1:]
if way != "worker":
    import zeusdb_vector_database


def ends(log_file):
    log_file.seek(0)
    return [match.end() for match in re.finditer(rb"search_complete.*\n", log_file.read())]


def search(_):
    import zeusdb_vector_database as z
    if way == "init":
        z.init_file_logging(".", "debug", "app.log")
    index = z.VectorDatabase().create("hnsw", dim=2)
    index.add({"vectors": [[0.1, 0.2]]})
    (name,) = os.listdir()
    sizes, waited = [], time.perf_counter() - began >= 1
    with open(name, "rb") as log_file:
        for number in range(1, 301):
            start, before = time.perf_counter(), waited
            index.search([0.1, 0.2], top_k=1)
            lasted = time.perf_counter() - start
            waited = lasted >= 1
            while (waited or before) and lasted < 60 and len(ends(log_file)) < number:
                time.sleep(0.01)
                lasted = time.perf_counter() - start
            sizes.append(os.fstat(log_file.fileno()).st_size)
        in_full(z.shutdown_logging, waited)
        written = ends(log_file)
    return len(written), sum(end > size for end, size in zip(written, sizes))


if __name__ == "__main__":
    with multiprocessing.get_context(method).Pool(1) as pool:
        print(pool.map(search, [0]))
"""


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_a_record_of_a_worker_is_in_the_log_file_when_its_call_returns(tmp_path, method):
    """A worker of multiprocessing writes each record of the engine to the log
    file before the call that makes the record returns, so none is lost
    however the worker ends: where the process that starts it imports the
    package as well, where the worker alone does, and where the worker calls
    init_file_logging(). A call that gives up on a write returns without its
    record there, and so can the next one."""
    script = tmp_path / "worker.py"
    script.write_text(_WORKER, encoding="utf-8")
    for way in ("both", "worker", "init"):
        folder = tmp_path / way
        folder.mkdir()
        settings = ({"ZEUSDB_DISABLE_AUTO_LOGGING": "1"} if way == "init"
                    else {"ZEUSDB_LOG_FILE": "app.log"})
        code, out, err = _import_in(
            f"import runpy; runpy.run_path({str(script)!r}, run_name='__main__')", folder, method,
            way, ENVIRONMENT="production", ZEUSDB_LOG_LEVEL="debug", **settings)
        assert code == 0 and out.strip() == "[(300, 0)]", (way, out, err[-2000:])


# ------------------------------------------------------------
# The log file in a forked child
# ------------------------------------------------------------
# The parent makes an index of each dim up to 500 and forks while records of
# them wait for the engine's thread. The child makes those of 1001 to 1100 and
# ends in the way the first argument names, and the parent makes ten more. For
# "again", the child forks a child that makes 100 more, and makes ten itself. For
# "threads", two threads of the child make 100 more each. For "wait", the parent
# makes one more index of dim 64 first, and waits at a lock of it. A child closes
# the file before it ends where one of its indexes took a second. The engine can
# have given up on a write then.
_FORK = WAIT_AT_A_LOCK + IN_FULL + r"""
import multiprocessing, os, sys, threading, warnings
warnings.simplefilter("ignore", DeprecationWarning)
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
if os.getenv("ZEUSDB_DISABLE_AUTO_LOGGING"):
    z.init_file_logging(".", "info", "app.log")
seconds = [0]


def make(dims):
    for dim in dims:
        began = time.perf_counter()
        z.VectorDatabase().create("hnsw", dim=dim)
        seconds.append(time.perf_counter() - began)


def child():
    seconds[:] = [0]
    make(range(1001, 1101))
    get_logger("app").error("in the child")


def end():
    if max(seconds) >= 1:
        in_full(z.shutdown_logging, waited=True)


if sys.argv[1] == "wait":
    wait_at_a_lock(z.VectorDatabase().create("hnsw", dim=64))
make(range(1, 501))
if sys.argv[1] == "multiprocessing":
    process = multiprocessing.get_context("fork").Process(target=lambda: (child(), end()))
    process.start()
    process.join()
    status = process.exitcode
else:
    pid = os.fork()
    if pid == 0:
        child()
        if sys.argv[1] == "exit":
            end()
            sys.exit()
        if sys.argv[1] == "again":
            if os.fork() == 0:
                make(range(1101, 1201))
                end()
                os._exit(0)
            make(range(1201, 1211))
            os.wait()
        if sys.argv[1] == "threads":
            threads = [threading.Thread(target=make, args=(range(first, first + 100),))
                       for first in (1101, 1201)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        if sys.argv[1] == "shutdown":
            closed = in_full(z.shutdown_logging, max(seconds) >= 1)
            print(closed, z.shutdown_logging(), flush=True)
            os._exit(0)
        end()
        os._exit(0)
    status = os.waitpid(pid, 0)[1]
make(range(501, 511))
print(status)
"""


def _dims_in_the_log(folder):
    """How often the log files of `folder` say that the engine made an index
    of each dim."""
    records = [json.loads(line) for path in folder.iterdir()
               for line in path.read_text(encoding="utf-8").splitlines()]
    return Counter(record["fields"]["dim"] for record in records
                   if record.get("fields", {}).get("operation") == "index_creation_complete")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("way", ["os._exit", "exit", "shutdown", "multiprocessing", "again",
                                 "threads", "wait"])
def test_the_engines_records_of_a_forked_child_are_in_the_log_file(tmp_path, way):
    """Each record of the engine is in the log file once, those that the
    parent writes before and after the fork and those of the child, however
    the child ends, under either rotation and after init_file_logging(). So it
    is where the thread that forks has waited at a lock of an index.
    shutdown_logging() in the child closes the child's file alone."""
    for name, settings in {
        "never": {"ZEUSDB_LOG_FILE": "app.log"},
        "daily": {"ZEUSDB_LOG_FILE": "app.log", "ZEUSDB_LOG_ROTATION": "daily"},
        "init": {"ZEUSDB_DISABLE_AUTO_LOGGING": "1"},
    }.items():
        folder = tmp_path / name
        folder.mkdir()
        code, out, err = _import_in(_FORK, folder, way, ENVIRONMENT="production",
                                    ZEUSDB_LOG_LEVEL="info", **settings)
        assert code == 0, err[-2000:]
        assert out.split() == (["True", "False", "0"] if way == "shutdown" else ["0"]), out
        last = {"again": 1210, "threads": 1300}.get(way, 1100)
        expected = Counter([*range(1, 511), *range(1001, last + 1)] + [64] * (way == "wait"))
        assert _dims_in_the_log(folder) == expected, name


_COUNT_THREADS = r"""
import os, warnings
warnings.simplefilter("ignore", DeprecationWarning)
import zeusdb_vector_database as z
pid = os.fork()
if pid == 0:
    before = len(os.listdir("/proc/self/task"))
    z.VectorDatabase().create("hnsw", dim=1)
    print(before, len(os.listdir("/proc/self/task")), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/task"), reason="/proc exists on Linux alone")
def test_a_forked_child_starts_a_thread_at_its_first_record_in_the_log_file(tmp_path):
    """A forked child has one thread up to its first record in the log file, and
    two after it. With its records on stderr, it has one."""
    for target, threads in (("file", "1 2"), ("stderr", "1 1")):
        code, out, err = _import_in(_COUNT_THREADS, tmp_path, ENVIRONMENT="production",
                                    ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="app.log",
                                    ZEUSDB_LOG_TARGET=target)
        assert code == 0 and out.strip() == threads, (target, out, err[-2000:])


# The log file is a pipe that nobody reads. A child makes three times the records
# that it holds, and ends in the way the first argument names. "fork" and "spawn"
# are workers of multiprocessing. For "again", the child forks a child that does
# the same. For "beside a write", a thread of the parent waits in a write as the
# parent forks, and the name of the file is then that of a pipe that has no
# reader. An alarm ends a process that waits for good.
_CHILD_AT_A_FULL_PIPE = r"""
import multiprocessing, os, signal, sys, time, warnings
import numpy as np
way = sys.argv[1]


def refuse():
    import zeusdb_vector_database as z
    index = z.VectorDatabase().create("hnsw", dim=1)
    for _ in range(10):
        assert index.add(np.full((100, 1), np.nan)).total_errors == 100


def fork_a_child(*then):
    import zeusdb_vector_database as z
    pid = os.fork()
    if pid:
        signal.signal(signal.SIGALRM, lambda *_: os.kill(pid, signal.SIGKILL))
        signal.alarm(60)
        return os.waitpid(pid, 0)[1]
    refuse()
    status = sum(call() for call in then)
    if way == "exit":
        sys.exit()
    if way == "shutdown":
        assert not any(z.shutdown_logging() for _ in range(100))
    os._exit(status != 0)


if __name__ == "__main__":
    warnings.simplefilter("ignore", DeprecationWarning)
    os.mkfifo("app.log")
    reads = os.open("app.log", os.O_RDONLY | os.O_NONBLOCK)
    if way in ("fork", "spawn"):
        process = multiprocessing.get_context(way).Process(target=refuse)
        process.start()
        process.join(60)
        process.kill()
        process.join()
        status = process.exitcode
    else:
        import zeusdb_vector_database
        if way == "beside a write":
            refuse()
            time.sleep(0.5)
            os.rename("app.log", "full.log")
            os.mkfifo("app.log")
        status = fork_a_child(*[fork_a_child] * (way == "again"))
    print(status, flush=True)
    os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo exists on POSIX alone")
@pytest.mark.parametrize("way", ["os._exit", "exit", "shutdown", "again", "beside a write",
                                 "fork", "spawn"])
def test_a_child_goes_on_where_its_log_file_takes_no_record(tmp_path, way):
    """Where the log file takes no record, the calls of a child cost one wait of
    a second in all, and the child ends, however it does. So does a child that
    it forks, and one forked while a thread of its parent waits in a write."""
    script = tmp_path / "child.py"
    script.write_text(_CHILD_AT_A_FULL_PIPE, encoding="utf-8")
    code, out, err = _run_in(
        f"import runpy; runpy.run_path({str(script)!r}, run_name='__main__')", tmp_path, way,
        ENVIRONMENT="production", ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_FILE="app.log")
    assert code == 0 and out.strip() == "0", (out, err[-2000:])


# A thread of the parent writes the first record of a save to a pipe that is
# full, and waits there as the parent forks. The child makes one index. An alarm
# ends a process that waits for good.
_FORK_BESIDE_A_WRITE = r"""
import os, signal, sys, threading, time, warnings
warnings.simplefilter("ignore", DeprecationWarning)
import zeusdb_vector_database as z
signal.alarm(120)
stream = {"stdout": 1, "stderr": 2}[os.environ["ZEUSDB_LOG_TARGET"]]
index = z.VectorDatabase().create("hnsw", dim=2)
os.set_blocking(stream, False)
for size in (4096, 1):
    try:
        while True:
            os.write(stream, b"\n" * size)
    except BlockingIOError:
        pass
os.set_blocking(stream, True)
writer = threading.Thread(target=index.save, args=("index.zdb",))
writer.start()
time.sleep(0.5)
os.mkdir("forking")
pid = os.fork()
if pid == 0:
    signal.alarm(30)
    z.VectorDatabase().create("hnsw", dim=1001)
    os._exit(0)
os.mkdir(f"ended {os.waitpid(pid, 0)[1]}")
writer.join()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("target", ["stderr", "stdout"])
def test_a_child_forked_while_a_thread_writes_to_a_stream_writes_its_records(tmp_path, target):
    """A child forked while a thread of its parent is inside a write to stderr
    or stdout does not wait for that thread, and writes its own record to the
    stream."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("ZEUSDB_")}
    env.update(ENVIRONMENT="production", ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT="json",
               ZEUSDB_LOG_TARGET=target)
    with subprocess.Popen([sys.executable, "-c", _FORK_BESIDE_A_WRITE], cwd=tmp_path, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as program:
        while program.poll() is None and not (tmp_path / "forking").exists():
            time.sleep(0.01)
        # The pipe stays full until the program is in the fork.
        time.sleep(0.5)
        out, err = program.communicate()
    assert program.returncode == 0 and "ended 0" in _entries(tmp_path), (out[-900:], err[-900:])
    assert '"dim":1001,' in {"stdout": out, "stderr": err}[target], (out[-900:], err[-900:])


# Two threads of one process log, one through the engine and one through
# get_logger(), while it forks 40 children, or up to the first child that does
# not end well. That process is the program, or a child of it where the
# argument is "child". Each of the 40 children changes to another folder and
# writes a record in both ways. It closes the file before it ends where that took a
# second. The engine can have given up on a write then. An alarm ends a process
# that waits for good.
_FORK_AMONG_THREADS = IN_FULL + r"""
import os, signal, sys, threading, warnings
warnings.simplefilter("ignore", DeprecationWarning)
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
done = threading.Event()


def make(dim):
    z.VectorDatabase().create("hnsw", dim=dim)


def repeat(log):
    while not done.is_set():
        log()


def fork_among_threads():
    signal.alarm(120)
    # The interpreter goes from one thread to another as often as it can.
    sys.setswitchinterval(0.00001)
    threads = [threading.Thread(target=repeat, args=(log,))
               for log in (lambda: make(2), lambda: get_logger("app").error("in the parent"))]
    for thread in threads:
        thread.start()
    ended = []
    for child in range(40):
        pid = os.fork()
        if pid == 0:
            signal.alarm(30)
            os.chdir("/")
            began = time.perf_counter()
            make(1001 + child)
            get_logger("app").error("in the child")
            if time.perf_counter() - began >= 1:
                in_full(z.shutdown_logging, waited=True)
            os._exit(0)
        ended.append(os.waitpid(pid, 0)[1])
        if ended[-1]:
            break
    done.set()
    for thread in threads:
        thread.join()
    print(set(ended), flush=True)


pid = os.fork() if sys.argv[1] == "child" else None
if pid:
    sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
fork_among_threads()
if pid == 0:
    os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
@pytest.mark.parametrize("process", ["program", "child"])
def test_a_child_forked_while_threads_log_writes_its_records(tmp_path, process):
    """A child forked while threads of its parent write the log file through
    the engine and through get_logger() waits for neither, and writes its own
    records in both ways. The parent goes on, be it the program or a child
    that the program forked."""
    code, out, err = _import_in(_FORK_AMONG_THREADS, tmp_path, process, ENVIRONMENT="production",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="app.log")
    assert code == 0 and out.strip() == "{0}", (out, err[-2000:])
    dims = _dims_in_the_log(tmp_path)
    assert [dims[1001 + child] for child in range(40)] == [1] * 40, dims
    assert (tmp_path / "app.log").read_text(encoding="utf-8").count('"in the child"') == 40


# ------------------------------------------------------------
# A program that reads its own stderr or stdout
# ------------------------------------------------------------


def _run_beside_its_own_pipe(script, cwd, target="stderr", *args, **overrides):
    """Run `script` with `args` after `OWN_PIPE`, as _import_in() runs a script,
    with the engine's records on the stream that `target` names."""
    settings = {"ENVIRONMENT": "production", "ZEUSDB_LOG_LEVEL": "trace",
                "ZEUSDB_LOG_FORMAT": "human", "ZEUSDB_LOG_TARGET": target, **overrides}
    return _import_in(OWN_PIPE + script, cwd, *args, **settings)


# Makes each call beside a full pipe, and says when it has ended. The queries of
# a batch run on threads of the engine, each tokenizer calls the engine again,
# and the last call but one comes from a thread that Python did not start.
_EACH_CALL = r"""
import ctypes
import zeusdb_vector_database as z
database = z.VectorDatabase()
index = database.create("hnsw", dim=2)
index.add({"ids": ["a"], "vectors": [[0.1, 0.2]]})


def search():
    index.search([0.1, 0.2], top_k=1)


def words(text):
    search()
    return text.split()


def on_a_thread_of_the_system(call):
    def start(_):
        call()
        return 0

    if os.name == "nt":
        system, start = ctypes.WinDLL("kernel32"), ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(start)
        system.CreateThread.restype = ctypes.c_void_p
        thread = ctypes.c_void_p(system.CreateThread(None, 0, start, None, 0, None))
        system.WaitForSingleObject(thread, 0xFFFFFFFF)
    else:
        system, start = ctypes.CDLL(None), ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(start)
        thread = ctypes.c_void_p()
        system.pthread_create(ctypes.byref(thread), None, start, None)
        system.pthread_join(thread, None)


def drop_beside_a_record():
    record = threading.Thread(target=search)
    record.start()
    journaled.clear()
    record.join()


texts = database.create("hnsw", dim=2, sparse={"tokenizer": words})
journaled = [database.create("hnsw", dim=2)]
journaled[0].journal_to("journaled.zdb", durability="interval", interval_ms=3_600_000)
journaled[0].add({"ids": ["a"], "vectors": [[0.1, 0.2]]})
calls = {
    "create": lambda: database.create("hnsw", dim=2),
    "add": lambda: index.add({"ids": ["b"], "vectors": [[0.1, float("nan")]]}),
    "search": search,
    "search of a batch": lambda: index.search([[0.1, 0.2]] * 64, top_k=1),
    "query": lambda: index.query([{"vector": [0.1, 0.2]}], top_k=1),
    "save": lambda: index.save("saved.zdb"),
    "load": lambda: database.load("saved.zdb"),
    "add of a text": lambda: texts.add({"ids": ["a"], "vectors": [[0.1, 0.2]], "texts": ["a b"]}),
    "query of a text": lambda: texts.query([{"text": "a"}], top_k=1),
    "search on a thread of the system": lambda: on_a_thread_of_the_system(search),
    "drop beside a record": drop_beside_a_record,
}
for name, call in calls.items():
    assert any(beside_a_full_pipe(call)), name
    print(name, file=said)
os._exit(0)
"""


@pytest.mark.parametrize("target", ["stderr", "stdout"])
def test_each_call_ends_where_a_thread_of_the_program_reads_the_records(tmp_path, target):
    """A program can put a pipe in place of its stderr or stdout and read it in
    a thread of its own, as a notebook kernel does. Each call then ends, however
    full the pipe is, since a thread writes a record of the engine with the
    interpreter released, be it a thread of the program that holds the
    interpreter or has released it, a thread of the engine or one that Python
    did not start."""
    code, out, err = _run_beside_its_own_pipe(_EACH_CALL, tmp_path, target)
    assert code == 0, (out, err[-2000:])


# Four threads add, search, save and log at the same time beside a full pipe,
# which a thread reads 1,000 bytes at a time.
_THREADS_BESIDE_A_PIPE = r"""
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
index = z.VectorDatabase().create("hnsw", dim=2)
sys.setswitchinterval(0.005)


def repeat(call):
    for turn in range(25):
        call(turn)


def together():
    calls = [
        lambda turn: index.add({"ids": [f"{turn}"], "vectors": [[turn, 1.0]]}),
        lambda turn: index.search([0.1, 0.2], top_k=1),
        lambda turn: index.save("saved.zdb"),
        lambda turn: get_logger("app").error(f"turn {turn}"),
    ]
    threads = [threading.Thread(target=repeat, args=(call,)) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


lines = beside_a_full_pipe(together)
assert index.get_vector_count() == sum(" - turn " in line for line in lines) == 25, lines
os._exit(0)
"""


def test_threads_that_call_and_log_go_on_beside_a_pipe_that_the_program_reads(tmp_path):
    """Threads that add, search, save and log at the same time all end where a
    thread of the program reads their records from a pipe that is full."""
    code, out, err = _run_beside_its_own_pipe(_THREADS_BESIDE_A_PIPE, tmp_path)
    assert code == 0, (out, err[-2000:])


# A load releases the interpreter before its first record, which waits beside a
# full pipe. The main thread then reads the pipe up to ten records with the
# interpreter held throughout, as ctypes.PyDLL calls the read of the C library.
_LOAD_BESIDE_A_HELD_INTERPRETER = r"""
import ctypes
import zeusdb_vector_database as z
database = z.VectorDatabase()
database.create("hnsw", dim=2).save("saved.zdb")
read = ctypes.PyDLL("ucrtbase")._read if os.name == "nt" else ctypes.PyDLL(None).read
reads, writes = os.pipe()
os.dup2(writes, stream)
fill = threading.Thread(target=os.write, args=(stream, b"\n" * 200_000))
fill.start()
os.read(reads, 1)
load = threading.Thread(target=database.load, args=("saved.zdb",))
load.start()
lines, part = 1, ctypes.create_string_buffer(4096)
while lines < 200_010:
    size = read(reads, part, 4096)
    lines += part.raw[:size].count(b"\n")
fill.join()
load.join()
os._exit(0)
"""


def test_a_call_that_has_released_the_interpreter_writes_its_records_without_it(tmp_path):
    code, out, err = _run_beside_its_own_pipe(_LOAD_BESIDE_A_HELD_INTERPRETER, tmp_path)
    assert code == 0, (out, err[-2000:])


# Another thread changes the array of a call at the record of its first refused
# row.
_CHANGE_AT_A_RECORD = r"""
import numpy as np
import zeusdb_vector_database as z
index = z.VectorDatabase().create("hnsw", dim=2, space="l2")
index.add(np.array([[0.0, 0.0]]))


def add(data, rows):
    results = []
    beside_a_full_pipe(lambda: results.append(index.add(data)), lambda: rows.fill(9.0))
    return results[0]


for form in (lambda rows: rows, lambda rows: {"ids": list("abcd"), "vectors": rows}):
    for dtype, value, words in (("float32", np.nan, "NaN"), ("float64", 1e300, "1e300")):
        rows = np.array([[1.0, 2.0], [0.1, value], [3.0, 4.0], [value, 0.2]], dtype)
        result = add(form(rows), rows)
        assert (rows == 9.0).all() and len(result.errors) == 2, result.errors
        assert all(words in error for error in result.errors), result.errors
        stored = [list(record["vector"]) for record in index.get_records(result.ids)]
        assert stored == [[1.0, 2.0], [3.0, 4.0]], stored
os._exit(0)
"""


def test_add_reads_the_array_that_the_caller_gave_where_a_thread_changes_it_at_a_record(tmp_path):
    """add() stores and names the values that the array has at the call, also
    where another thread changes them while add() writes a record."""
    code, out, err = _run_beside_its_own_pipe(_CHANGE_AT_A_RECORD, tmp_path,
                                              ZEUSDB_LOG_LEVEL="error")
    assert code == 0, (out, err[-2000:])


# Another thread changes the query of a search at the record that refuses it.
_CHANGE_A_QUERY_AT_ITS_RECORD = r"""
import numpy as np
import zeusdb_vector_database as z
index = z.VectorDatabase().create("hnsw", dim=2)


def refusal(query):
    try:
        index.search(query)
    except ValueError as error:
        return str(error)


for form in (list, np.array):
    words = "Search vector contains invalid value at index 1: "
    assert refusal(form([0.1, 1e300])) == words + "1e300, which a float32 holds as inf"
    query, refusals = form([0.1, 1e300]), []
    beside_a_full_pipe(lambda: refusals.append(refusal(query)), lambda: query.__setitem__(1, 9.0))
    assert (query[1], refusals) == (9.0, [words + "inf"]), refusals
os._exit(0)
"""


def test_search_names_no_value_that_a_thread_writes_in_the_query_at_a_record(tmp_path):
    """The error of a refused query names the value that the caller gave, and the
    one that the float32 holds where another thread changes the query."""
    code, out, err = _run_beside_its_own_pipe(_CHANGE_A_QUERY_AT_ITS_RECORD, tmp_path,
                                              ZEUSDB_LOG_LEVEL="error")
    assert code == 0, (out, err[-2000:])


_ONE_SETUP = r"""
from zeusdb_vector_database import _engine
target, form, *written = sys.argv[1:]
json = form == "json"
said_there = "".join(beside_a_full_pipe(
    lambda: _engine._start_logging("trace", json, target, "", False)))
for words in written:
    assert said_there.count(words) == 1, (words, said_there)
os._exit(0)
"""


@pytest.mark.parametrize("target, form, rust_log, written", [
    ("stderr", "human", "", ["ZeusDB logging initialized successfully"]),
    ("stdout", "human", "", ["ZeusDB logging initialized successfully"]),
    ("stderr", "json", "zeusdb_vector_database=trace,a=b=c",
     ["ignoring `a=b=c`", "ZeusDB logging initialized successfully"])])
def test_a_setup_ends_where_a_thread_of_the_program_reads_what_it_writes(
        tmp_path, target, form, rust_log, written):
    """The setup asks whether the stream of the human format is a terminal,
    names each part of RUST_LOG that it cannot read, and writes its record, all
    with the interpreter released."""
    code, out, err = _run_beside_its_own_pipe(_ONE_SETUP, tmp_path, target, target, form, *written,
                                              ZEUSDB_DISABLE_AUTO_LOGGING="1", RUST_LOG=rust_log)
    assert code == 0, (out, err[-2000:])


# The first setup writes its record beside a full pipe. Once that setup has run, a
# thread of the program, or a child that it forks, asks for another and ends,
# before anything reads the pipe.
_TWO_SETUPS = r"""
import signal, time, warnings
import zeusdb_vector_database as z
from zeusdb_vector_database import _engine
warnings.simplefilter("ignore", DeprecationWarning)
second = []


def in_a_thread():
    thread = threading.Thread(target=lambda: second.append(z.init_logging()))
    thread.start()
    thread.join()


def in_a_child():
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        os._exit(z.init_logging())
    second.append(os.waitpid(pid, 0)[1] != 0)


def ask_again():
    while not z.is_logging_initialized():
        time.sleep(0.001)
    {"thread": in_a_thread, "child": in_a_child}[sys.argv[1]]()


beside_a_full_pipe(lambda: _engine._start_logging("trace", True, "stderr", "", False), ask_again)
assert second == [False], second
os._exit(0)
"""


@pytest.mark.parametrize("second", ["thread", pytest.param("child", marks=pytest.mark.skipif(
    not hasattr(os, "fork"), reason="os.fork exists on POSIX alone"))])
def test_a_second_setup_ends_while_the_record_of_the_first_waits_for_its_stream(tmp_path, second):
    """init_logging() returns False in another thread of the program, and in a
    child that the program forks, also while the record of the first setup waits
    for its stream. The program goes on."""
    code, out, err = _run_beside_its_own_pipe(_TWO_SETUPS, tmp_path, "stderr", second,
                                              ZEUSDB_DISABLE_AUTO_LOGGING="1")
    assert code == 0, (out, err[-2000:])


# A pipe over each descriptor of the journal makes its last sync fail. The
# record of that failure comes from the thread that syncs the journal, for which
# the drop of the index waits.
_DROP_BESIDE_A_FAILED_SYNC = r"""
import zeusdb_vector_database as z
index = z.VectorDatabase().create("hnsw", dim=2)
index.journal_to("journaled.zdb", durability="interval", interval_ms=3_600_000)
index.add({"ids": ["a"], "vectors": [[0.1, 0.2]]})
held = [index]
del index
_, writes = os.pipe()
for descriptor in os.listdir("/proc/self/fd"):
    try:
        if os.readlink(f"/proc/self/fd/{descriptor}").endswith(".zdbseg"):
            os.dup2(writes, int(descriptor))
    except FileNotFoundError:
        pass
lines = beside_a_full_pipe(held.clear)
assert sum("could not sync" in line for line in lines) == 1, lines
os._exit(0)
"""


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="Linux alone has /proc/self/fd")
def test_an_index_goes_where_the_thread_that_syncs_its_journal_waits_in_a_record(tmp_path):
    code, out, err = _run_beside_its_own_pipe(_DROP_BESIDE_A_FAILED_SYNC, tmp_path,
                                              ZEUSDB_LOG_LEVEL="error")
    assert code == 0, (out, err[-2000:])


# Two threads wait in the write of a record of the engine and one in that of a
# record of get_logger() as the program forks, since the reader of the pipe
# waits for the fork. The child makes, fills and searches an index of its own.
_FORK_BESIDE_A_PIPE = r"""
import re, signal, warnings
import zeusdb_vector_database as z
from zeusdb_vector_database.logging_config import get_logger
warnings.simplefilter("ignore", DeprecationWarning)
forked, ended = threading.Event(), []


def work(dim):
    index = z.VectorDatabase().create("hnsw", dim=dim)
    index.add({"ids": ["a"], "vectors": [[0.5] * dim]})
    return [hit["id"] for hit in index.search([0.5] * dim, top_k=1)]


def fork():
    threads = [threading.Thread(target=work, args=(dim,)) for dim in (2, 3)]
    threads.append(threading.Thread(target=get_logger("app").error, args=("in the parent",)))
    for thread in threads:
        thread.start()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        os._exit(work(1001) != ["a"])
    forked.set()
    ended.append(os.waitpid(pid, 0)[1])
    for thread in threads:
        thread.join()
    work(4)


work(5)
lines = beside_a_full_pipe(fork, forked.wait)
made = re.findall(r'operation="index_creation_complete" dim=([0-9]+)', " ".join(lines))
assert (ended, sorted(made)) == ([0], ["1001", "2", "3", "4"]), (ended, lines)
os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork exists on POSIX alone")
def test_a_child_forked_while_threads_write_to_a_full_pipe_works_with_an_index(tmp_path):
    """The child writes its own records to the pipe, each once, and ends, and
    the parent goes on."""
    code, out, err = _run_beside_its_own_pipe(_FORK_BESIDE_A_PIPE, tmp_path)
    assert code == 0, (out, err[-2000:])


# The program fills its stderr, waits for the word of the test, and ends while a
# record of a daemon thread waits there. The last object that Python drops makes
# one record more.
_END_BESIDE_A_RECORD = r"""
import faulthandler, os, sys, threading
import numpy as np
import zeusdb_vector_database as z
faulthandler.dump_traceback_later(60, exit=True, file=sys.stdout)
sys.setswitchinterval(1000)
index = z.VectorDatabase().create("hnsw", dim=2)
index.add(np.array([[0.1, 0.2]]))
refused = np.array([[0.1, np.nan]])


class Last:
    def __init__(self):
        self.write, self.add, self.refused = os.write, index.add, refused

    def __del__(self):
        self.write(1, b"ending\n")
        self.add(self.refused)


sys.last = Last()
threading.Thread(target=os.write, args=(2, b"\n" * 200_000), daemon=True).start()
os.read(0, 1)
threading.Thread(target=index.add, args=(refused,), daemon=True).start()
"""


def test_a_program_ends_while_a_record_of_a_thread_waits_for_its_stream(tmp_path):
    """The record is in the stream once something reads it, and so is one that
    the program makes as Python ends."""
    env = {name: value for name, value in os.environ.items()
           if not name.startswith("ZEUSDB_") and name != "RUST_LOG"}
    env.update(ENVIRONMENT="production", ZEUSDB_LOG_LEVEL="error", ZEUSDB_LOG_TARGET="stderr")
    with subprocess.Popen([sys.executable, "-c", _END_BESIDE_A_RECORD], cwd=tmp_path, env=env,
                          bufsize=0, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as program:
        # A reader that finds the first byte finds the pipe full.
        program.stderr.read(1)
        program.stdin.write(b"\n")
        program.stdin.flush()
        said = program.stdout.readline()
        out, err = program.communicate(timeout=120)
    assert (said.strip(), program.returncode) == (b"ending", 0), (said + out, err[-2000:])
    assert err.count(b'"error":') == 2, err[-2000:]
