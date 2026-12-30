# ============================================================================
# zeusdb_vector_database/logging_config.py
# Smart Auto-Configuration for ZeusDB Vector Database Logging
# ============================================================================

"""The setup of logging, and ``get_logger()`` for records of your own.

The first import of the package sets logging up. To choose the level,
the format, and the destination, set environment variables before it.
For the variables, see
https://docs.zeusdb.com/en/latest/vector_database/logging.html.
"""

import logging
import os
import sys
import io
import json
import calendar
import datetime
import errno
import math
import time
import warnings
from typing import Dict, Any
from threading import Lock, get_native_id
import shutil

from . import _engine

if os.name == 'nt':
    import msvcrt

# Module-level flag for clean state management
_logging_configured = False
_config_lock = Lock()

# The handler that writes the log file for the Python layer, where it opened one.
# A reload of this module keeps it.
_log_file_handler = globals().get('_log_file_handler')

# The published name for the auto-logging disable flag, and its deprecated
# alias. Both are read, so the documented variable works and a process that set
# the alias keeps working.
_DISABLE_AUTOLOG_VAR = 'ZEUSDB_DISABLE_AUTO_LOGGING'
_DISABLE_AUTOLOG_VAR_DEPRECATED = 'ZEUSDB_DISABLE_AUTOLOG'


def _autolog_disabled() -> bool:
    """Return True if the caller has asked for auto-configuration to be skipped."""
    truthy = ('true', '1', 'yes')
    return any(
        os.getenv(name, '').strip().lower() in truthy
        for name in (_DISABLE_AUTOLOG_VAR, _DISABLE_AUTOLOG_VAR_DEPRECATED)
    )


def _unknown(name, typed, valid, default):
    """The notice of the variable name, whose value typed is not one it takes."""
    return f"Invalid {name}={typed!r}. Valid {valid}. Using default: {default}"


def _flag_notices():
    """A notice for each disable flag that says neither yes nor no."""
    known = ('', 'true', '1', 'yes', 'false', '0', 'no', 'off')
    typed = {name: os.getenv(name, '') for name in (_DISABLE_AUTOLOG_VAR, _DISABLE_AUTOLOG_VAR_DEPRECATED)}
    return [_unknown(name, value, 'values: true/false, 1/0, yes/no', 'false')
            for name, value in typed.items() if value.strip().lower() not in known]


def _give_notice(text):
    """Tell the user text, at the line that imports the package."""
    warnings.warn(text, UserWarning, stacklevel=4)


def _names_a_folder(path):
    """True where path names a folder and so no file: where its last part
    is empty, '.' or '..', being a root, a drive or a path that ends in a
    separator, or where it is a folder that exists. file_in_folder in
    bindings/python/src/logging.rs keeps the same rule, so the two layers
    refuse the same paths."""
    return os.path.basename(path) in ('', os.curdir, os.pardir) or os.path.isdir(path)


def _auto_configure_logging():
    """
    Smart auto-configuration that handles the 3 key scenarios:
    1. Silent by default (minimal logging)
    2. Easy debugging when needed
    3. Production-ready logging in deployments

    Also coordinates Python + Rust logging for consistency.

    Private. Called once from the package __init__, and never intended as a user
    entry point.
    """
    global _logging_configured

    with _config_lock:
        if _logging_configured:
            return

        # Respect disable flag early
        disabled = _autolog_disabled()
        notices = _flag_notices()
        if not disabled:
            config = _get_smart_defaults(_detect_environment())
            notices += config['notices']

        # Where a notice is an error, as under python -W error, the import ends
        # here with nothing set up.
        for notice in notices:
            _give_notice(notice)

        if not disabled:
            # Only attach Python handlers if we really should (respects enterprise setups)
            if _should_configure_logging():
                _configure_python_logging(config)
            _configure_rust_logging(config)

        _logging_configured = True

def _detect_environment() -> str:
    """
    Detect the runtime environment to apply appropriate defaults.
    
    Returns:
        str: 'production', 'development', 'testing', 'jupyter', or 'ci'
    """
    # Check for explicit environment setting first
    env = os.getenv('ENVIRONMENT', '').lower()
    if env in ('prod', 'production'):
        return 'production'
    elif env in ('dev', 'development'):
        return 'development'
    elif env in ('test', 'testing'):
        return 'testing'
    
    # Auto-detect based on runtime indicators
    if os.getenv('PYTEST_CURRENT_TEST'):
        return 'testing'
    elif os.getenv('JUPYTER_SERVER_ROOT') or os.getenv('JPY_PARENT_PID'):
        return 'jupyter'
    elif os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('GITLAB_CI'):
        return 'ci'
    elif os.getenv('KUBERNETES_SERVICE_HOST') or os.getenv('DOCKER_CONTAINER'):
        return 'production'
    elif 'pytest' in sys.modules:
        return 'testing'
    elif 'IPython' in sys.modules or 'get_ipython' in globals():
        return 'jupyter'
    else:
        # Default to development for interactive use
        return 'development'

# Every spelling of a level, resolved to the one name this module works in.
#
# Python's `logging` calls it WARNING and CRITICAL, and Rust's tracing filter
# calls it warn and has no critical at all, so each layer reads the other's
# spelling, and ZEUSDB_LOG_LEVEL=warn and ZEUSDB_LOG_LEVEL=warning name the
# same level in both.
#
# This is the Python half of the table. `known_level` in bindings/python/src/
# logging.rs is the Rust half, and it reads every spelling here as the same level.
_LEVEL_ALIASES = {
    'WARN': 'WARNING',
    'WARNING': 'WARNING',
    'ERR': 'ERROR',
    'ERROR': 'ERROR',
    'FATAL': 'CRITICAL',
    'CRITICAL': 'CRITICAL',
    'DEBUG': 'DEBUG',
    'INFO': 'INFO',
    'TRACE': 'TRACE',
}


def _canonical_level(level: str) -> str:
    """One level name from any spelling of it, or, if unknown, the name
    stripped and upper cased."""
    upper = level.strip().upper()
    return _LEVEL_ALIASES.get(upper, upper)


def _get_smart_defaults(env_context: str) -> Dict[str, Any]:
    """
    Get smart defaults based on environment context.
    Environment variables override defaults wherever their value is valid.
    config['notices'] holds a text for each variable whose value is not.
    """
    # Base configuration for each environment
    defaults = {
        'production': {
            'level': 'ERROR',        # 1. Silent by default in production
            'format': 'json',        # 3. Production-ready structured logs
            'include_timestamp': True,
            'include_process_info': True,
            'console_output': False,  # Typically log to file/external systems
        },
        'development': {
            'level': 'WARNING',      # 1. Mostly silent, but show important issues
            'format': 'human',       # 2. Easy debugging - human readable
            'include_timestamp': True,
            'include_process_info': False,
            'console_output': True,
        },
        'testing': {
            'level': 'CRITICAL',     # 1. Very silent during tests
            'format': 'human',
            'include_timestamp': False,
            'include_process_info': False,
            'console_output': False,  # Don't pollute test output
        },
        'jupyter': {
            'level': 'INFO',         # 2. Easy debugging in notebooks
            'format': 'human',       # 2. Readable for exploration
            'include_timestamp': False,  # Cleaner in notebooks
            'include_process_info': False,
            'console_output': True,
        },
        'ci': {
            'level': 'WARNING',      # Show issues but not too verbose
            'format': 'human',       # Readable in CI logs
            'include_timestamp': True,
            'include_process_info': False,
            'console_output': True,
        }
    }
    
    config = defaults.get(env_context, defaults['development']).copy()
    
    config['notices'] = notices = []

    # Environment variable overrides with validation. An empty value is an
    # unset one.
    env_level = os.getenv('ZEUSDB_LOG_LEVEL', '')
    level = _canonical_level(env_level)
    if level in _LEVEL_ALIASES.values():
        config['level'] = level
    elif level:
        notices.append(_unknown(
            'ZEUSDB_LOG_LEVEL', env_level,
            'levels: DEBUG, INFO, WARNING, ERROR, CRITICAL, TRACE', config['level']))

    # Handle TRACE level: Keep it for Rust, but use DEBUG for Python (since Python doesn't have TRACE)
    config['rust_level'] = config['level']
    if config['level'] == 'TRACE':
        config['level'] = 'DEBUG'

    env_format = os.getenv('ZEUSDB_LOG_FORMAT', '')
    if env_format.lower() in ('human', 'json'):
        config['format'] = env_format.lower()
    elif env_format:
        notices.append(_unknown(
            'ZEUSDB_LOG_FORMAT', env_format, 'formats: human, json', config['format']))

    config['log_file'] = os.getenv('ZEUSDB_LOG_FILE')

    # ZEUSDB_LOG_TARGET names where the engine's records go. Its default is
    # file where a log file is set and not empty, and stderr otherwise.
    config['target'] = 'file' if config['log_file'] else 'stderr'
    env_target = os.getenv('ZEUSDB_LOG_TARGET', '')
    if env_target.lower() in ('stdout', 'stderr', 'file'):
        config['target'] = env_target.lower()
    elif env_target:
        notices.append(_unknown(
            'ZEUSDB_LOG_TARGET', env_target, 'targets: stdout, stderr, file', config['target']))

    # ZEUSDB_LOG_ROTATION says whether the engine starts a new file each day.
    env_rotation = os.getenv('ZEUSDB_LOG_ROTATION', '')
    rotation = env_rotation.strip().lower()
    config['daily'] = rotation == 'daily'
    if rotation not in ('', 'daily', 'never'):
        notices.append(_unknown(
            'ZEUSDB_LOG_ROTATION', env_rotation, 'values: daily, never', 'never'))

    # Special handling for boolean environment variables with validation
    env_console = os.getenv('ZEUSDB_LOG_CONSOLE', '')
    if env_console.lower() in ('true', '1', 'yes', 'on'):
        config['console_output'] = True
    elif env_console.lower() in ('false', '0', 'no', 'off'):
        config['console_output'] = False
    elif env_console:
        notices.append(_unknown(
            'ZEUSDB_LOG_CONSOLE', env_console, 'values: true/false, 1/0, yes/no, on/off',
            str(config['console_output']).lower()))

    return config


def _should_configure_logging() -> bool:
    """
    Determine if we should configure logging or respect existing setup.
    
    Returns:
        bool: True if we should configure, False if existing setup should be preserved
    """
    # Check if explicit disable flag is set
    if _autolog_disabled():
        return False
    
    # Check if root logger already has handlers (enterprise setup)
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return False
    
    # Check if a logger of ZeusDB already has a handler that this module did not make
    return all(
        type(handler).__module__ == __name__
        for name in ('zeusdb', 'zeusdb.vector')
        for handler in logging.getLogger(name).handlers
    )

def _configure_rust_logging(config: Dict[str, Any]) -> None:
    """Set the engine's logging up with the settings the Python layer has."""
    # Map Python log levels to Rust tracing levels (including TRACE support)
    py2rs = {
        "CRITICAL": "error",
        "ERROR": "error",
        "WARNING": "warn",
        "INFO": "info",
        "DEBUG": "debug",
        "TRACE": "trace"  # Support TRACE level for Rust
    }
    _engine._start_logging(
        level=py2rs[config['rust_level']],
        json=config['format'] == 'json',
        target=config['target'],
        log_file=config['log_file'] or 'zeusdb.log',
        daily=config['daily'],
    )


def _configure_python_logging(config: Dict[str, Any]):
    """Configure Python logging.

    A record goes to the log file, where one is set and opens, and to the
    console, where the console is on or no such file is open.
    """
    global _log_file_handler

    # Get our hierarchical logger
    logger = logging.getLogger('zeusdb.vector')
    logger.setLevel(getattr(logging, config['level']))
    
    # Prevent duplicate logs immediately when we add handlers
    logger.propagate = False
    logger.handlers.clear()  # Avoid dupes if init runs twice

    console_handler = _ConsoleHandler()
    file_handler = None
    file_error = None
    if config['log_file']:
        try:
            file_handler = _open_log_file(config['log_file'])
        except OSError as e:
            file_error = e

    # Configure formatters and attach handlers
    for handler in (console_handler, file_handler):
        if handler is not None:
            handler.setLevel(getattr(logging, config['level']))
            handler.setFormatter(_create_formatter(config))
    if config['console_output'] or file_handler is None:
        logger.addHandler(console_handler)
    else:
        file_handler.after = console_handler
    if file_handler is not None:
        logger.addHandler(file_handler)
    _log_file_handler = file_handler

    if file_error is not None:
        _log_file_error(logger, config['log_file'], file_error)


def _open_log_file(path):
    """Open the log file and make its folder.

    Args:
        path: The value of ZEUSDB_LOG_FILE.

    Returns:
        _LogFileHandler: The handler that writes the file.

    Raises:
        OSError: If path names a folder, or if the file cannot be opened.
    """
    # A path that names a folder names no file, so it is refused before any
    # folder is made.
    if _names_a_folder(path):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)

    # Ensure directory exists
    log_dir = os.path.dirname(path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    return _LogFileHandler(path)


def _log_file_error(logger: logging.Logger, path, error) -> None:
    """Log that the log file cannot be opened, with detailed context."""
    parent_dir = os.path.dirname(path)
    exists = os.path.exists(parent_dir)
    writable = os.access(parent_dir, os.W_OK) if exists else None
    if not parent_dir:
        # A bare name is in the working folder, which may be gone.
        try:
            parent_dir, exists = os.getcwd(), True
        except OSError:
            parent_dir = 'unknown'

    # Check available disk space (cross-platform)
    try:
        space = f"{shutil.disk_usage(parent_dir if exists else os.getcwd()).free:,} bytes"
    except Exception:
        space = 'unknown'  # Disk space check failed, but that's not critical

    logger.error(
        "Could not create log file '%s': %s. Using console logging only. "
        "Diagnostic info - Parent dir: '%s' (exists: %s, writable: %s), "
        "Available space: %s, Error code: %s",
        path, error, parent_dir, exists, writable, space, error.errno
    )


def shutdown_logging() -> bool:
    """Write the log records that wait, and close the log file.

    Python does this when it exits. To read or move the file from the same
    process, or to end the process with ``os._exit()``, make
    ``shutdown_logging()`` your last call of the package. The file takes
    no more records after it, and one of ``get_logger()`` that would go
    there goes to stderr.

    If the file takes nothing for one second, the call gives up, and the
    records that wait can be lost. Call it again once the file takes
    records.

    Returns:
        bool: ``True`` if the call closed the file. ``False`` if no file
        was open, or if the call gave up.
    """
    # Each is None where it gave up.
    engine = _engine._close_log_file()
    python = _log_file_handler is not None and _log_file_handler.end(wait=engine is not None)
    return None not in (engine, python) and (engine or python)


class _ConsoleHandler(logging.StreamHandler):
    """Writes each record to what sys.stderr is at that moment, up to a
    setStream() that names another stream."""

    def __init__(self):
        super().__init__()
        self._stderr = self.stream

    def emit(self, record):
        if self.stream is self._stderr:
            self.stream = self._stderr = sys.stderr
        super().emit(record)


def _open_to_append(path, flags):
    """An opener for Windows, whose descriptor adds each write to the end of
    the file in one step, as one of os.O_APPEND does on other systems."""
    # Makes the file, or raises the error that names it.
    os.close(os.open(path, flags))
    return msvcrt.open_osfhandle(_engine._append_handle(path), os.O_NOINHERIT)


class _AppendFile(io.FileIO):
    """The log file, open to add to its end alone.

    write() takes the text of a record and gives it to the system in one call.
    The record is whole in the file, whatever the engine or another process
    adds to it.
    """

    def __init__(self, path):
        super().__init__(path, 'a', opener=_open_to_append if os.name == 'nt' else None)
        # The thread in a call to the system that writes the file, or None.
        self.writer = None

    def write(self, text):
        data = text.encode('utf-8', 'backslashreplace')
        self.writer = get_native_id()
        try:
            while data:
                data = data[super().write(data):]
        finally:
            self.writer = None


class _LogFileHandler(logging.FileHandler):
    """Writes each record to the log file, up to the end() of the file."""

    def __init__(self, path):
        super().__init__(path, encoding='utf-8')
        # The handler that takes the records after end(), or None where they
        # are on the console already.
        self.after = None
        self.ended = False
        # Whether end() has given up on a record that is not written since.
        self.gave_up = False

    def _open(self):
        return _AppendFile(self.baseFilename)

    def emit(self, record):
        if not self.ended:
            super().emit(record)
            self.gave_up = False
        elif self.after is not None:
            self.after.handle(record)

    def end(self, wait):
        """Close the file for good, and return whether it was open.

        Leave the file open and return None where another thread is at a
        record, and the system holds its writes to the file for one second of
        this wait, or the rest of its work takes 30 seconds. The system does
        not hold a write while its thread has a processor or waits for one,
        where _is_scheduled() tells. Where wait is false, or an earlier call
        has given up on that record, do so at once.
        """
        wait = wait and not self.gave_up
        # How many turns of the wait found a write of that thread that the
        # system holds, and how many did not. 20 turns take one second, and
        # 600 take 30.
        held = other = 0
        while not self.lock.acquire(timeout=0.05 if wait else 0):
            writer = getattr(self.stream, 'writer', None)
            if writer is not None and not _engine._is_scheduled(writer):
                held += 1
            else:
                other += 1
            if not wait or held == 20 or other == 600:
                self.gave_up = True
                return None
        try:
            was_open = self.stream is not None
            self.ended = True
            self.close()
            return was_open
        finally:
            self.release()


# 1970-01-01T00:00:00Z, the instant a record's time is counted from.
_UNIX_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)

# 400 Gregorian years, in seconds. The calendar's dates, weekdays and leap
# days repeat after them.
_SECONDS_IN_400_YEARS = 146097 * 86400


def _local_time(created):
    """The local time of the record time created, as time.localtime gives
    it. Where the C library cannot convert created, as Windows' cannot
    before 1970, this converts the moment a whole number of 400-year periods
    away that falls in the years 2370 to 2769, and gives it the year of
    created. The calendar repeats after 400 years, so the date, the weekday
    and the time of day are those of created, and the local offset is the
    one the C library's rules give in that later year."""
    try:
        return time.localtime(created)
    except (OSError, OverflowError):
        seconds = math.floor(created)
        periods = seconds // _SECONDS_IN_400_YEARS - 1
        shifted = seconds - periods * _SECONDS_IN_400_YEARS
        local = time.localtime(shifted)
        offset = calendar.timegm(local) - shifted
        return time.struct_time((local.tm_year + 400 * periods, *local[1:9], local.tm_zone, offset))


def _create_formatter(config: Dict[str, Any]) -> logging.Formatter:
    """Create appropriate formatter based on configuration."""
    
    if config['format'] == 'json':
        return _JSONFormatter(
            include_timestamp=config['include_timestamp'],
            include_process_info=config['include_process_info']
        )
    else:
        # Human-readable format
        format_parts = []
        
        if config['include_timestamp']:
            format_parts.append('%(asctime)s')
        
        if config['include_process_info']:
            format_parts.append('%(process)d')
        
        format_parts.extend(['%(name)s', '%(levelname)s', '%(message)s'])
        
        format_string = ' - '.join(format_parts)
        
        formatter = _HumanFormatter(
            format_string,
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        # The record's local time, before 1970 as well, on every system.
        formatter.converter = _local_time
        return formatter

# The attributes every log record holds before a call adds its extras, being
# those of a record made with none, and the two a formatter sets on a record.
# Logger.makeRecord refuses an extra under any of these names, so the fields a
# call adds are exactly the attributes outside this set.
_RECORD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", logging.INFO, "", 0, "", (), None))
) | {"message", "asctime"}


def _fields(record, own=()):
    """Each field that a call added to record, as its name and its value.

    A name in own, the names of the record's own parts, gets an underscore
    after it, and one more for as long as that is the name of another field.
    """
    added = {name: value for name, value in vars(record).items() if name not in _RECORD_ATTRIBUTES}
    for name, value in added.items():
        written = name
        while written in own or (written != name and written in added):
            written += '_'
        yield written, value


def _text(value):
    """str(value), or a text that names its class where that raises."""
    try:
        return str(value)
    except Exception:
        return f'<unprintable {type(value).__name__} object>'


def _json_text(value, ensure_ascii=True):
    """The JSON text of a field's value, on one line.

    What JSON has no type for is written as its str(), be it the value or a
    part of it, and so is a value that JSON cannot hold for another reason,
    such as a list that holds itself.
    """
    options = {'separators': (',', ':'), 'ensure_ascii': ensure_ascii}
    try:
        return json.dumps(value, default=_text, allow_nan=False, **options)
    except Exception:
        return json.dumps(_text(value), **options)


class _HumanFormatter(logging.Formatter):
    """Human-readable formatter, which writes each field a call added after
    the message, as name=value.

    Private. The only consumer is _create_formatter in this module.
    """

    def formatMessage(self, record):
        fields = [f' {_json_text(str(name), False)[1:-1]}={_json_text(value, False)}'
                  for name, value in _fields(record)]
        return super().formatMessage(record) + ''.join(fields)


class _JSONFormatter(logging.Formatter):
    """JSON formatter for production logging with proper timestamp handling.

    Private. The only consumer is _create_formatter in this module.
    """
    
    def __init__(self, include_timestamp=True, include_process_info=True):
        super().__init__()
        self.include_timestamp = include_timestamp
        self.include_process_info = include_process_info
    
    def formatTime(self, record, datefmt=None):
        """Override to get proper microsecond precision (time.strftime ignores %f)."""
        # The UTC time counted from the epoch, which datetime holds from year
        # 1 to 9999 on every system. fromtimestamp asks the C library, which
        # on Windows gives no UTC time more than 12 hours before 1970.
        dt = _UNIX_EPOCH + datetime.timedelta(seconds=record.created)
        return f"{dt:%Y-%m-%dT%H:%M:%S}.{dt.microsecond:06d}Z"
    
    def format(self, record):
        log_entry = {
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        if self.include_timestamp:
            # Use the same key Rust emits in tracing JSON
            log_entry['timestamp'] = self.formatTime(record)  # RFC 3339 string
            # The same time in epoch seconds, under a key of its own
            log_entry['timestamp_epoch'] = record.created
        
        if self.include_process_info:
            log_entry['process'] = record.process
            log_entry['thread'] = record.thread
        
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        if record.stack_info:
            log_entry['stack_info'] = self.formatStack(record.stack_info)
        
        # Add any extra fields from the log record
        fields = [f',{json.dumps(str(name))}:{_json_text(value)}' for name, value in _fields(record, log_entry)]
        return json.dumps(log_entry, separators=(',', ':'))[:-1] + ''.join(fields) + '}'

def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger of Python's ``logging`` for records of your own.

    Its records follow the level, the format, and the log file that you
    set for the package. Where no log file is open, they go to stderr. If
    you set up ``logging`` before the first import of the package, they go
    to your handlers instead. Pass your own fields in ``extra``. For the
    settings, see
    https://docs.zeusdb.com/en/latest/vector_database/logging.html.

    Args:
        name (str, optional): The name of the logger, which stands after
            ``zeusdb.vector.`` in each record. Defaults to ``None``, which
            gives the logger ``zeusdb.vector``.

    Returns:
        logging.Logger: The logger. The same ``name`` gives the same one.

    Example:
        >>> from zeusdb_vector_database.logging_config import get_logger
        >>> logger = get_logger("app")
        >>> logger.warning("Import done", extra={"records": 3})
        >>> logger.name
        'zeusdb.vector.app'
    """
    if name:
        return logging.getLogger(f'zeusdb.vector.{name}')
    else:
        return logging.getLogger('zeusdb.vector')

# ============================================================================
# ENVIRONMENT VARIABLE DOCUMENTATION
# ============================================================================

"""
SUPPORTED ENVIRONMENT VARIABLES:

ZEUSDB_LOG_LEVEL: TRACE, DEBUG, INFO, WARNING, ERROR, CRITICAL
    WARN, ERR and FATAL are read as WARNING, ERROR and CRITICAL
    Default: WARNING (development, ci), ERROR (production), CRITICAL (testing),
    INFO (jupyter)

ZEUSDB_LOG_FORMAT: human, json  
    Default: human (development, testing, jupyter, ci), json (production)

ZEUSDB_LOG_FILE: /path/to/logfile.log
    Default: None (console only)

ZEUSDB_LOG_TARGET: stdout, stderr, file
    Default: file where ZEUSDB_LOG_FILE is set and not empty, stderr otherwise

ZEUSDB_LOG_CONSOLE: true, false, 1, 0, yes, no, on, off
    Default: true (development, jupyter, ci), false (production, testing)
    Where no log file is open, the console takes the records of the Python
    layer with false as well

ZEUSDB_LOG_ROTATION: daily, never
    Default: never. For the records of the Rust layer in the file target

RUST_LOG: a tracing filter
    Read by the Rust layer alone, ahead of ZEUSDB_LOG_LEVEL

NO_COLOR: set to any value
    Turns off coloured output in the Rust layer

ZEUSDB_DISABLE_AUTO_LOGGING: true, 1, yes
    Default: unset (set to one of the above to disable all auto-configuration
    in both the Python and the Rust layer)

ZEUSDB_DISABLE_AUTOLOG: true, 1, yes
    Deprecated alias for ZEUSDB_DISABLE_AUTO_LOGGING, honoured for compatibility

ENVIRONMENT: production, development, testing, or prod, dev, test
    Used for auto-detection if set explicitly

An unknown value of a ZEUSDB_ variable that the import reads gives a
UserWarning, and the default is used. Where ZEUSDB_DISABLE_AUTO_LOGGING or its
alias disables the auto-configuration, the import reads these two alone.

USAGE EXAMPLES:

# Silent by default
python app.py

# Easy debugging  
ZEUSDB_LOG_LEVEL=DEBUG python app.py

# Production ready
ENVIRONMENT=production ZEUSDB_LOG_FORMAT=json ZEUSDB_LOG_FILE=/var/log/app.log python app.py

# Disable auto-configuration (use your own logging setup)
ZEUSDB_DISABLE_AUTO_LOGGING=true python app.py
"""