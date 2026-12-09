"""Logging configuration through environment variables, exercised in subprocesses."""

import errno
import os
import re
import sys
import subprocess
import json

import pytest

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
        [sys.executable, "-c", code],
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
# flag and _configure_rust_logging uses os.environ.setdefault, so a second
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

    Every ZEUSDB_ variable is stripped first. The parent pytest process has
    already imported the package, and _configure_rust_logging writes
    ZEUSDB_LOG_LEVEL, ZEUSDB_LOG_FORMAT and ZEUSDB_LOG_TARGET into its own
    os.environ, so an inherited copy would leak the parent's configuration into
    the child and the combination under test would not be the one running.
    PYTEST_CURRENT_TEST is dropped for the same reason, since it drives
    _detect_environment.
    """
    return _run_script_with_logging_env(_WORKLOAD, **overrides)


def _run_script_with_logging_env(script, **overrides):
    """The body of _run_with_logging_env, for a workload other than the default."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k != "PYTEST_CURRENT_TEST"}
    env.update(overrides)

    proc = subprocess.run(
        [sys.executable, "-c", script],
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

    # With no ZEUSDB_LOG_TARGET and no log file, _configure_rust_logging
    # defaults the target to stderr, so nothing lands on stdout.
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
_SPAN_LINE = re.compile(r"^\S+\s+INFO\s+(?:\w+:)*(\w+): (enter|exit)(?: |$)")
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
    daily believing rotation was on while the file grew unbounded. The warning
    is emitted at warn, which is the default level, so it is visible without
    turning logging up.
    """
    log_file = tmp_path / "zeus.log"

    _run_with_logging_env(
        ZEUSDB_LOG_LEVEL="debug",
        ZEUSDB_LOG_FORMAT="json",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
        ZEUSDB_LOG_ROTATION="dayly",
    )

    assert [p.name for p in tmp_path.glob("*")] == ["zeus.log"]

    entries = _json_lines(log_file.read_text(encoding="utf-8", errors="ignore"))
    warnings = [
        entry for entry in entries
        if entry["level"] == "WARN"
        and "Unrecognised ZEUSDB_LOG_ROTATION" in entry["fields"]["message"]
    ]
    assert len(warnings) == 1
    assert warnings[0]["fields"]["value"] == "dayly"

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

    ZEUSDB_DISABLE_AUTO_LOGGING is what the documentation site, the package
    README and the Python layer name, and both layers read both names.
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
    """Both layers read the flag as set only for true, 1 or yes.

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
# trace level, so one Python call produces five. The appender's worker writes
# one record per call to the operating system, so a producer at that ratio
# outruns it and the backlog grows for the whole run. That is what makes the
# loss large and the measurement deterministic rather than a race on the last
# line.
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


# ------------------------------------------------------------
# Test 104: the file appender is drained before the process exits
# ------------------------------------------------------------
def test_file_logging_is_drained_at_exit(tmp_path):
    """Everything queued reaches the file, not merely what the worker got to.

    The file target hands each formatted record to a worker thread over a
    channel and returns. A worker thread is killed at process exit wherever it
    happens to be, and dropping the appender's guard is the only drain that
    channel has, so a guard parked in a static that is never dropped loses the
    whole backlog rather than a last line. Importing the module registers the
    drain with atexit.

    Counting the span enters against the span exits is what makes this
    self-checking. A truncated log has fewer of both than the number of
    searches, and its final record is an enter with no matching exit.
    """
    log_file = tmp_path / "zeus.log"

    _run_script_with_logging_env(
        _BURST_WORKLOAD,
        ZEUSDB_LOG_LEVEL="trace",
        ZEUSDB_LOG_FORMAT="human",
        ZEUSDB_LOG_TARGET="file",
        ZEUSDB_LOG_FILE=str(log_file),
    )

    text = log_file.read_text(encoding="utf-8", errors="ignore")
    assert text.count("search: enter") == _BURST_SEARCHES
    assert text.count("search: exit") == _BURST_SEARCHES

    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert "search: exit" in lines[-1], lines[-1]


# ------------------------------------------------------------
# Test 105: the drain is callable, and calling it twice is harmless
# ------------------------------------------------------------
_DRAIN_PROBE = """
import atexit, json
before = atexit._ncallbacks()
import zeusdb_vector_database as zdb
after = atexit._ncallbacks()

v = zdb.VectorDatabase()
idx = v.create('hnsw', dim=4)
idx.add({'vectors': [[0.1, 0.2, 0.3, 0.4]]})

print(json.dumps({
    'hooks_added_on_import': after - before,
    'first': zdb.shutdown_logging(),
    'second': zdb.shutdown_logging(),
}))
"""


def test_shutdown_logging_drains_on_demand_and_is_idempotent(tmp_path):
    """The drain is exposed, not only wired to exit.

    It returns True when it took a guard and dropped it, and False when there
    was nothing to drain, which is the second call and every target other than
    file. The atexit hook runs it again at exit, so the second-call answer is
    the one that keeps that harmless.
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
    """The Python layer falls back to the environment's default for a level
    it does not recognise, and writes that default where the Rust layer reads
    it, so the Rust layer runs at it too rather than at its own fallback of
    warn. In production the default is ERROR, so a warning the engine emits
    is not written."""
    script = r"""
import os
import zeusdb_vector_database as zdb
print("level", os.environ.get("ZEUSDB_LOG_LEVEL"))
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
    assert "level ERROR" in out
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
    development is WARNING, the Python layer says so, and the engine writes
    its warning."""
    script = r"""
import logging
import os
import zeusdb_vector_database as zdb
print("level", os.environ.get("ZEUSDB_LOG_LEVEL"))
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
    assert "level WARNING" in out and "python WARNING" in out, out
    assert (f"Invalid ZEUSDB_LOG_LEVEL='{value.upper()}'. Valid levels: DEBUG, INFO, WARNING, "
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
# A folder or a log file init_file_logging() cannot use
# ------------------------------------------------------------
def _stdout_with_auto_logging_off(script):
    """The stdout of `script` run in a fresh interpreter with every ZEUSDB_
    setting and RUST_LOG removed and the automatic setup off."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k not in ("PYTEST_CURRENT_TEST", "RUST_LOG")}
    env["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=True,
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
    assert python[0]["message"].startswith(f"Failed to create log file '{log_file}': "), python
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
    """Where ZEUSDB_LOG_FORMAT is unrecognised, the Python layer says it
    uses the environment's default, and the engine writes that format to the
    target named: JSON to stderr in production, and human records to the
    file ZEUSDB_LOG_FILE names in development."""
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
    """Where ZEUSDB_LOG_TARGET is unrecognised or empty, the Python layer
    replaces it with its default, stderr where no log file is set and the
    file where one is, and says so for a value that is not empty, and the
    engine writes the format ZEUSDB_LOG_FORMAT names to that target, in
    development and at the production default."""
    words = (f"Invalid ZEUSDB_LOG_TARGET='{target.lower()}'. Valid targets: stdout, stderr, "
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


def _import_in(script, cwd, *args, **overrides):
    """Run `script` with `args` in a fresh interpreter in `cwd`, with the
    environment _run_script_with_logging_env gives one, and return its exit
    code, stdout and stderr."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ZEUSDB_") and k != "PYTEST_CURRENT_TEST"}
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
_CREATE_AND_DRAIN = r"""
import zeusdb_vector_database as z
z.VectorDatabase().create("hnsw", dim=2, expected_size=10)
z.shutdown_logging()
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
    attaching its own, the engine alone reads ZEUSDB_LOG_FILE, and a path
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
    script = _CREATE_AND_DRAIN + "import os\nprint(os.environ['ZEUSDB_LOG_TARGET'])\n"
    code, out, err = _import_in(script, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_FILE="")
    assert code == 0 and out.split() == ["created", "stderr"], err[-2000:]
    assert _entries(tmp_path) == []
    code, out, err = _import_in(script, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FILE="",
                                ZEUSDB_LOG_TARGET="file")
    assert code == 0 and out.split() == ["created", "file"], err[-2000:]
    assert _entries(tmp_path) == ["zeusdb.log"]
    written = (tmp_path / "zeusdb.log").read_text(encoding="utf-8", errors="ignore")
    assert "HNSW index created successfully" in written, written[-600:]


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
import logging
import zeusdb_vector_database
logger = logging.getLogger("zeusdb.vector")
[formatter] = [handler.formatter for handler in logger.handlers]
for created in (-1.0, -14182940.5, -1577923200.0, -11644473600.0, 95617584000.0, 253402300799.0):
    record = logging.LogRecord("zeusdb.vector", logging.INFO, "script.py", 1, "a", None, None)
    record.created = created
    print(formatter.formatTime(record, formatter.datefmt))
record = logger.makeRecord("zeusdb.vector", logging.WARNING, "script.py", 1, "a record", None, None)
record.created = -14182940.5
logger.handle(record)
print("logged")
"""


@pytest.mark.parametrize("form, times, written", [
    ("json", ["1969-12-31T23:59:59.000000Z", "1969-07-20T20:17:39.500000Z",
              "1920-01-01T00:00:00.000000Z", "1601-01-01T00:00:00.000000Z",
              "5000-01-01T00:00:00.000000Z", "9999-12-31T23:59:59.000000Z"],
     '"timestamp":"1969-07-20T20:17:39.500000Z"'),
    ("human", ["1969-12-31 23:59:59", "1969-07-20 20:17:39", "1920-01-01 00:00:00",
               "1601-01-01 00:00:00", "5000-01-01 00:00:00", "9999-12-31 23:59:59"],
     "1969-07-20 20:17:39 - zeusdb.vector - WARNING - a record"),
], ids=["json", "human"])
def test_each_formatter_writes_a_record_time_the_c_library_cannot_convert(tmp_path, form, times,
                                                                        written):
    """Each formatter of the Python layer writes a record whose time is
    before 1970 or past the C library's last year, as Windows' library
    refuses both, on every system: the JSON one in UTC, and the human one in
    local time, which TZ=UTC0 makes UTC here."""
    code, out, err = _import_in(_RECORD_TIMES_ON_EVERY_CLOCK, tmp_path, ENVIRONMENT="development",
                                ZEUSDB_LOG_LEVEL="info", ZEUSDB_LOG_FORMAT=form,
                                ZEUSDB_LOG_CONSOLE="true", TZ="UTC0")
    assert code == 0, err[-2000:]
    assert out.split("\n")[:7] == times + ["logged"]
    assert "--- Logging error ---" not in err, err[-2000:]
    assert written in err, err[-2000:]
