"""The ``VectorDatabase`` class, which makes and opens an index."""
import operator
from typing import Dict, Any, Optional
from ._engine import _create_hnsw_index
# Index types are registered in _index_types and dispatched in _build_index.


def _integer_text(value: Any) -> str:
    """`value` as a refusal or a warning writes it: as str() writes it, or,
    where Python refuses to write an integer the value is or holds, as
    _unwritable_text writes it. Python refuses to write an integer past its
    limit on the digits of an integer string, so the words name such a value
    whatever its size."""
    try:
        return str(value)
    except ValueError:
        return _unwritable_text(value)


def _repr_text(value: Any) -> str:
    """`value` as a refusal writes it where it quotes the value as repr()
    writes it, or, where Python refuses to write an integer the value is or
    holds, as _unwritable_text writes it."""
    try:
        return repr(value)
    except ValueError:
        return _unwritable_text(value)


def _unwritable_text(value: Any, open_ids: tuple = ()) -> str:
    """`value`, which Python refused to write, in the words a refusal names
    it by. An integer is named by its count of bits. A list, a tuple, a dict,
    a set, a frozenset or a value of a type derived from one is written as
    repr() writes that built-in type, each value it holds as repr() writes
    it or, where Python refuses, in these words, so an integer is named
    wherever it sits, and one that holds itself is written where it recurs
    as repr() writes it there. Any other value is named as a value Python
    cannot write as a string. `open_ids` holds the id of each container
    being written."""
    if isinstance(value, int):
        return f"an integer of {value.bit_length()} bits"
    if not isinstance(value, (list, tuple, dict, set, frozenset)):
        return "a value Python cannot write as a string"
    if id(value) in open_ids:
        if isinstance(value, list):
            return "[...]"
        return "(...)" if isinstance(value, tuple) else "{...}"
    inner = open_ids + (id(value),)

    def held(item: Any) -> str:
        try:
            return repr(item)
        except ValueError:
            return _unwritable_text(item, inner)

    if isinstance(value, dict):
        return "{" + ", ".join(f"{held(key)}: {held(item)}" for key, item in value.items()) + "}"
    items = ", ".join(held(item) for item in value)
    if isinstance(value, list):
        return f"[{items}]"
    if isinstance(value, tuple):
        return f"({items},)" if len(value) == 1 else f"({items})"
    if isinstance(value, frozenset):
        return f"frozenset({{{items}}})"
    return f"{{{items}}}"


def _setting_text(value: Any) -> str:
    """`value` as a refusal quotes a setting it does not take: as str()
    writes it, lower cased as the setting is read and in single quotes, or,
    where Python refuses to write an integer the value is or holds, as
    _integer_text writes it with no quotes, since those words are not the
    value."""
    try:
        return f"'{str(value).lower()}'"
    except ValueError:
        return _integer_text(value)


def _is_numpy_bool(value: Any) -> bool:
    """Whether `value` is a NumPy bool, told by the name of its type. This
    module does not import NumPy."""
    kind = type(value)
    return kind.__module__ == "numpy" and kind.__name__ == "bool"


def _as_integer(value: Any) -> Any:
    """`value` as the engine reads an integer argument: the int that its
    `__index__` gives, or `value` itself where it is an int already, is a
    NumPy bool or gives none, so that a refusal names it as the caller gave
    it."""
    # A NumPy release that gives its bool an `__index__` warns at each call of it.
    if isinstance(value, int) or _is_numpy_bool(value):
        return value
    try:
        return operator.index(value)
    except TypeError:
        return value


class VectorDatabase:
    """The entry point, whose ``create()`` and ``load()`` return an index.

    ``VectorDatabase()`` takes no argument, and one object serves every
    index that you make or open.
    """

    # Index type name to a one line description. Deliberately not a mapping to
    # a constructor. A registry that held one would hand a user a way to build
    # an index without the defaults create() applies, which is the second
    # construction path this factory exists to prevent.
    # One entry. A registry holding a commented line for an index type that does
    # not exist is a promise, so it describes what exists, and an index type is
    # added here when it is built.
    _index_types: Dict[str, str] = {
        "hnsw": "Hierarchical Navigable Small World graph",
    }

    # The largest dim and expected_size the engine takes, being MAX_DIM and
    # MAX_EXPECTED_SIZE in crates/hnsw/src/collection/construct.rs. Read by
    # _engine_takes alone, so a rule here that derives from either value
    # stands aside for a value the engine refuses.
    _ENGINE_MAX_DIM = 65_536
    _ENGINE_MAX_EXPECTED_SIZE = 100_000_000

    @staticmethod
    def _engine_takes(value: Any, ceiling: int) -> bool:
        """Whether the engine takes `value`, as `_as_integer` gives it, for an
        argument from 1 to `ceiling`.

        The engine reads the argument through `__index__`, and refuses a value
        that has none, one below zero, zero and one above `ceiling`, before it
        reads the quantization config.
        """
        if _is_numpy_bool(value) and hasattr(value, "__index__"):
            value = int(value)
        return isinstance(value, int) and 1 <= value <= ceiling

    @staticmethod
    def _build_index(index_type: str, **kwargs) -> Any:
        """Dispatch to the extension factory for the requested index type."""
        if index_type == "hnsw":
            return _create_hnsw_index(**kwargs)
        raise ValueError(f"No builder registered for index type '{index_type}'")

    @staticmethod
    def _default_m(expected_size: Any) -> int:
        """Graph degree for an index of this declared size.

        16 up to an expected_size of 25,000 and 32 above it. A graph too
        sparse for its record count loses recall that no search width
        recovers, and raising m costs memory and build time, so the ladder
        raises m only where the declared size needs it.

        The ladder stops at 32, and an m above that is left to the caller.

        expected_size is a declaration rather than a limit, so understating it
        leaves the graph under-provisioned for the data that actually arrives.
        No add() revises m; index.rebuild(m=...) is what changes it.

        A non-integer expected_size returns 16 so that the Rust layer reports
        the real validation error instead of this function raising a worse one.
        """
        if isinstance(expected_size, bool) or not isinstance(expected_size, int):
            return 16
        return 32 if expected_size > 25_000 else 16

    @staticmethod
    def _warn_if_selection_disabled(m: Any, ef_construction: Any, pending: list) -> None:
        """Add a warning to `pending` where ef_construction switches the
        neighbour selection heuristic off at layer zero.

        `select_neighbours` in `crates/core/src/graph/mutable/insert.rs` opens
        with `if candidates.len() <= nb_neighbours_asked`, and in that branch it
        copies every candidate into the neighbour list and returns. The budget
        is `2 * m` at layer zero and `m` above it, both set in `plan` in the
        same file.

        The candidate list is exactly `ef_construction` long once the index
        holds more records than that, which is a property of `search_layer`
        rather than an assumption. Insertion passes it no filter, so every
        point it pushes into the candidate heap it also pushes into the result
        heap, and the result heap is trimmed only above `ef`. While the result
        heap is short it therefore holds every visited point, which makes the
        nearest unexplored candidate a member of it and leaves the early
        return unable to fire. The traversal
        therefore stops either at `ef` results or with the whole reachable
        component visited. At ef_construction `2 * m` layer zero keeps every
        candidate the construction search returns, and one above it the
        heuristic runs and prunes, so the flip lands exactly on `2 * m` and
        needs no margin. `neighbour_selection_threshold_is_twice_m` in the
        Rust guard tests holds that.

        The threshold is therefore `ef_construction <= 2 * m` and the warning
        carries no slack. Slack would claim something the source does not say,
        and would warn of a pair whose heuristic runs.

        A pair the Rust layer is going to reject returns without warning, so
        that an invalid m or ef_construction produces its real validation error
        and nothing else. That covers a non-integer of either, an
        ef_construction below 1, and an m outside the 2 to 256 the graph
        accepts.
        """
        integral = (
            isinstance(m, int) and not isinstance(m, bool)
            and isinstance(ef_construction, int)
            and not isinstance(ef_construction, bool)
        )
        if not integral or ef_construction < 1 or not 2 <= m <= 256:
            return

        budget = 2 * m
        if ef_construction > budget:
            return

        # The largest m that leaves the heuristic running at this
        # ef_construction. Below the floor of 2 there is no such m, so the
        # message offers the one remedy that exists.
        largest_m = (ef_construction - 1) // 2
        remedy = f"Raise ef_construction above {budget}"
        if largest_m >= 2:
            remedy += f", or lower m to {largest_m} or below"

        pending.append(
            f"ef_construction={ef_construction} is not greater than 2*m={budget}, "
            f"so the neighbour selection heuristic does not run at layer zero. Layer zero "
            f"insertion keeps every candidate the construction search returns, in "
            f"distance order, and prunes none of them. {remedy}, to run it."
        )

    def __init__(self):
        pass

    @staticmethod
    def _validate_indexed_fields(fields: Any) -> list:
        """The shape of a declared field list, checked here first.

        A single string, a value that is not iterable and a name that is not
        a string are refused here with TypeError, against the argument
        the caller wrote. The count of fields, the names themselves and a
        name given twice are held to their rules by the Rust constructor
        alone, which holds a directory loaded from disk to the same rules and
        raises ValueError.
        """
        if isinstance(fields, str):
            raise TypeError(
                f"indexed_fields must be a list of field names, not a single string. "
                f"Pass indexed_fields=['{fields}'] to declare one field."
            )
        try:
            names = list(fields)
        except TypeError:
            raise TypeError(
                f"indexed_fields must be a list of metadata field names, got "
                f"{type(fields).__name__}."
            ) from None
        for name in names:
            if not isinstance(name, str):
                # A name repr() refuses to write, being an integer past
                # Python's limit on the digits of an integer string, is named
                # by its type alone.
                try:
                    held = f"{name!r}, of type {type(name).__name__}"
                except ValueError:
                    held = f"a name of type {type(name).__name__}"
                raise TypeError(
                    f"indexed_fields must hold field names as strings, but it holds {held}."
                )
        return names

    def create(self, index_type: str = "hnsw", quantization_config: Optional[Dict[str, Any]] = None, *,
               dim: Optional[int] = None, space: str = "cosine", m: Optional[int] = None,
               ef_construction: int = 200, expected_size: int = 10000,
               indexed_fields: Optional[list[str]] = None,
               sparse: Optional[Dict[str, Any]] = None) -> Any:
        """Create an empty index for vectors of one width.

        ``dim`` is required, and every other argument has a default. For how to
        choose the settings, see
        https://docs.zeusdb.com/en/latest/vector_database/usage/create.html.

        Args:
            index_type (str, optional): The type of the index, one that
                ``available_index_types()`` lists. Defaults to ``"hnsw"``.
            dim (int): The number of values in each vector, from 1 to 65,536.
                Required.
            space (str, optional): The distance metric, ``"cosine"``,
                ``"l2"``, ``"l1"``, or ``"dot"``. Defaults to ``"cosine"``.
            m (int, optional): Sets how many links each record keeps in the
                graph, from 2 to 256. Defaults to ``16``, or to ``32`` for an
                ``expected_size`` above 25,000.
            ef_construction (int, optional): The number of candidates that the
                index weighs to link a new record, from 1 to 4,096. Keep it
                above twice ``m``. Defaults to ``200``.
            expected_size (int, optional): The number of records that you plan
                to add, from 1 to 100,000,000. The index accepts more.
                Defaults to ``10000``.
            quantization_config (dict, optional): Stores each vector as a
                shorter code, once the index holds enough records to train.
                Defaults to ``None``, which keeps full-precision vectors. The
                keys are:

                - ``type`` (str): ``"int8"`` for scalar quantization, with any
                  ``space``, or ``"pq"`` for product quantization, with
                  ``"cosine"`` or ``"l2"``. Required.
                - ``training_size`` (int): The number of records that train
                  the index, 1,000 or more. Defaults to ``10000``.
                - ``storage_mode`` (str): ``"quantized_only"``, or, with
                  ``"pq"``, ``"quantized_with_raw"``, which also keeps the
                  full-precision vectors. Defaults to ``"quantized_only"``.
                - ``subvectors`` (int): With ``"pq"``, the number of groups
                  that a vector splits into, a divisor of ``dim``. Defaults to
                  the divisor from 8 to 192 closest to ``round(dim / 32)``, or
                  to the largest one below 8 where ``dim`` has none in that
                  range.
                - ``bits`` (int): With ``"pq"``, from 1 to 8. The codebook
                  holds 2^bits patterns for each group. Defaults to ``8``.
                - ``scale`` (str): With ``"int8"``, how the scales are fitted.
                  Defaults to ``"per_dimension"``, one scale for each
                  dimension.

            indexed_fields (list[str], optional): The metadata fields that
                filters read from columns, up to 32. A filter can name any
                other field too. Defaults to ``None``, which declares none.
            sparse (dict, optional): Declares a sparse space, for text or
                sparse vectors beside the dense ones. ``query()`` searches it.
                Defaults to ``None``, which declares none. Every key is
                optional:

                - ``tokenizer`` (str or callable): Makes the space take text.
                  ``"simple"`` lowercases a text, and makes a term of each run
                  of letters and digits. A callable takes a ``str`` and
                  returns its terms. Without a tokenizer, the space takes
                  sparse vectors.
                - ``weighting`` (str or dict): ``"bm25"``, the default for
                  text, or ``"dot"``, the default for sparse vectors.
                  ``{"type": "bm25", "k1": 1.2, "b": 0.75}`` sets the
                  parameters, and shows their defaults. ``k1`` is from 0 to
                  2^40, and ``b`` is from 0 to 1.
                - ``name`` (str): The name of the space, and of its folder in
                  a saved directory, so pass a folder name, other than
                  ``"default"``, that is valid on every system. Defaults to
                  ``"sparse"``.
                - ``unlink`` (str): When the index drops the postings of a
                  removed record, one for each of its terms: ``"eager"`` at
                  once, ``"lazy"`` when they pass ``lazy_threshold_percent``
                  of the postings of a term, and ``"strand"`` in
                  ``compact()``. Defaults to ``"lazy"``.
                - ``lazy_threshold_percent`` (int): With ``"lazy"``, from 0 to
                  100. Defaults to ``10``.

        Returns:
            HNSWIndex: The new index.

        Raises:
            OverflowError: If an integer argument does not fit in 64 bits.
            TypeError: If ``dim`` is missing, an argument has another name or
                type, or a ``dict`` holds a key, a ``name``, or a
                ``tokenizer`` of another type.
            ValueError: If a value is outside its range, a ``dict`` holds an
                unknown key or another wrong value, or two settings do not go
                together.

        Warns:
            UserWarning: If a setting is likely to cost recall, memory, or
                search time, such as an ``ef_construction`` at or below twice
                ``m``. The message says what to change.

        Example:
            >>> from zeusdb_vector_database import VectorDatabase
            >>> vdb = VectorDatabase()
            >>> index = vdb.create("hnsw", dim=384, expected_size=50000)
            >>> index.dim, index.space, index.m, len(index)
            (384, 'cosine', 32, 0)
        """
        # A wrong type is a TypeError, as the docstring says, before the
        # name is read. None is not a str either.
        if not isinstance(index_type, str):
            raise TypeError(
                f"index_type must be a str such as 'hnsw', got {type(index_type).__name__}."
            )
        index_type = index_type.strip().lower()

        if index_type not in self._index_types:
            available = ', '.join(sorted(self._index_types.keys()))
            raise ValueError(f"Unknown index type '{index_type}'. Available: {available}")
        
        # dim is required, and it is the only parameter here that is.
        #
        # A default width would build an index that rejects every vector of
        # any other width with a dimension mismatch, reporting the mistake at
        # the add rather than at the call that made it. There is no safe
        # default: a width is either declared or inferred from the first
        # batch, and this engine declares it.
        #
        # There is no value that could be right. Every other default here is
        # either measured on this index's own data or right for the large
        # majority of callers, and a width is right only for the models that
        # produce it. TypeError rather than ValueError, because this is a
        # missing argument and that is what Python raises for one.
        if index_type == "hnsw" and dim is None:
            raise TypeError(
                "create() requires 'dim', the width of the vectors this index will hold. "
                "There is no default because dim has to equal the width your embedding "
                "model produces, and an index built at any other width rejects every "
                "vector you add to it. Read it off one embedding with len(vector), or "
                "pass the width your model documents."
            )

        # Every rule below reads the integers that the engine reads.
        dim = _as_integer(dim)
        m = _as_integer(m)
        ef_construction = _as_integer(ef_construction)
        expected_size = _as_integer(expected_size)

        # The declared filterable fields, checked against the caller's argument
        # before anything else runs. None means no declaration.
        if indexed_fields is not None:
            indexed_fields = self._validate_indexed_fields(indexed_fields)

        # Every warning this call gives waits in `pending` until the engine has
        # built the index, so a call the engine refuses raises its refusal and
        # gives no warning.
        pending = []
        
        if index_type == "hnsw":
            # An m that is not given is derived from expected_size.
            if m is None:
                m = self._default_m(expected_size)
            # No default combination reaches the warning: the default m is 16 or
            # 32, so the budget is 32 or 64, and the default ef_construction of
            # 200 clears both.
            self._warn_if_selection_disabled(m, ef_construction, pending)

        # Validate and process quantization config
        if quantization_config is not None:
            quantization_config = self._validate_quantization_config(
                quantization_config, dim, expected_size, m=m, pending=pending
            )

        # Always pass quantization_config parameter
        if quantization_config is not None:
            # Remove keys with None values and internal keys
            clean_config = {k: v for k, v in quantization_config.items() if not k.startswith('_') and v is not None}
        else:
            clean_config = None

        # What the builder raises reaches the caller as it is: ValueError for a
        # value its rules refuse and TypeError for a value of the wrong type, in
        # the engine's words.
        index = self._build_index(
            index_type,
            dim=dim,
            space=space,
            m=m,
            ef_construction=ef_construction,
            expected_size=expected_size,
            quantization_config=clean_config,
            indexed_fields=indexed_fields,
            sparse=sparse,
        )

        # The index is built, so the warnings are given, in the order the
        # checks above added them. stacklevel 2 attributes each to the create()
        # the caller wrote.
        import warnings
        for message in pending:
            warnings.warn(message, UserWarning, stacklevel=2)
        return index


    def load(self, path: str, tokenizer: Any = None, durability: Optional[str] = None,
             interval_ms: Optional[int] = None, checkpoint_only: bool = False,
             repair: bool = False) -> Any:
        """Open a saved index from its directory.

        Where the directory has a journal, ``load()`` replays the changes in
        it, and the index goes on journaling. The index then holds the
        directory until Python frees it. Copy or move the directory and its
        journal together, once no index holds them. For how to journal an
        index, see
        https://docs.zeusdb.com/en/latest/vector_database/journaling.html.

        To go on journaling a directory in an earlier format, ``load()`` saves
        it in the present one. Copy the directory and its journal before that
        load, if an earlier release must still open them.

        ``load()`` moves the journal files that an earlier save or upgrade left
        into the ``quarantine`` folder of the journal, and a ``RuntimeWarning``
        or a log record names that folder. Delete it once you need nothing in
        it.

        Args:
            path (str): The directory that ``save()``, ``journal_to()``,
                ``checkpoint()``, or ``backup()`` wrote.
            tokenizer (str or callable, optional): The callable that
                ``create()`` took as the ``tokenizer`` of a sparse space.
                Defaults to ``None``, which fits every other index.
            durability (str, optional): For a journaled directory, the policy
                of the journal from this load on, ``"call"``,
                ``"interval"``, or ``"none"``, as in ``journal_to()``.
                Defaults to ``"call"``, whatever the policy was before.
            interval_ms (int, optional): For ``"interval"``, the milliseconds
                from a change to its flush, 1 or more. Defaults to ``10``.
            checkpoint_only (bool, optional): ``True`` opens the last save of
                a journaled directory, and leaves its journal as it is. Save
                that index into another directory. Defaults to ``False``.
            repair (bool, optional): ``True`` repairs a damaged journal. It
                keeps every whole call before the damage, and moves the rest
                into the ``quarantine`` folder of the journal. Defaults to
                ``False``.

        Returns:
            HNSWIndex: The index. Its ``recovery`` property tells what the
            load did.

        Raises:
            FileNotFoundError: If the directory, one of its files, its
                journal, or every segment file in the journal is missing. Put
                them back, or open the last save with
                ``checkpoint_only=True`` where the journal is lost.
            OverflowError: If an integer argument does not fit in 64 bits.
            RuntimeError: If another index holds the directory, the directory
                needs a later release, or the index needs another
                ``tokenizer`` or none. Also if ``load()`` finds that data it
                needs has changed since it was written, or that the journal
                belongs to another index or holds the changes of a later save.
                In both cases, pass ``repair=True`` if the message names it, or
                restore the directory and its journal together from a copy.
            TypeError: If an argument has another type.
            ValueError: If an argument has another value, two arguments do not
                go together, or you pass ``durability`` for a directory
                without a journal.

        Warns:
            RuntimeWarning: If ``load()`` repairs the journal, finds or moves
                a journal file whose changes the index may miss, replaces an
                unreadable creation time with the time of the last save or of
                the load, or opens the index read-only. The message gives the
                details.

        Example:
            >>> from zeusdb_vector_database import VectorDatabase
            >>> vdb = VectorDatabase()
            >>> index = vdb.create("hnsw", dim=2)
            >>> index.journal_to("notes.zdb")
            >>> result = index.add({"id": "a", "values": [0.1, 0.2]})
            >>> del index
            >>> index = vdb.load("notes.zdb")
            >>> len(index), index.recovery["replayed"]
            (1, 1)
        """
        from ._engine import _load_index  # Direct function import
        return _load_index(path, tokenizer, durability=durability, interval_ms=interval_ms,
                           checkpoint_only=checkpoint_only, repair=repair)


    def _validate_quantization_config(self, config: Dict[str, Any], dim: int,
                                      expected_size: Any = None, *, m: Any,
                                      pending: list) -> Dict[str, Any]:
        """
        Validate and normalize quantization configuration.

        Args:
            config: Raw quantization configuration
            dim: Vector dimension for validation. Under 'pq', a dim the engine
                refuses skips every rule after the key checks and leaves the
                Rust layer to report the real validation error.
            expected_size: The declared record count, used only to warn where
                the index would never reach its training size and to decide
                whether the fixed memory quantization costs can be repaid.
                None, a non-integer or a value the engine refuses skips both
                checks and leaves the Rust layer to report the real validation
                error.
            m: The graph degree, used only to decide whether the fixed memory
                can be repaid. A non-integer skips that check and leaves the
                Rust layer to report the real validation error.
            pending: The list each warning of the configuration is added to.
                create() gives them once the engine has built the index.

        Returns:
            Validated and normalized configuration

        Raises:
            TypeError: If config is not a dict or holds a key that is not a str.
            ValueError: If configuration is invalid
        """
        if not isinstance(config, dict):
            raise TypeError("quantization_config must be a dictionary")
        for key in config:
            if not isinstance(key, str):
                # A key repr() refuses to write, being an integer past
                # Python's limit on the digits of an integer string, is named
                # by its type alone.
                try:
                    held = f"the key {key!r}, of type {type(key).__name__}"
                except ValueError:
                    held = f"a key of type {type(key).__name__}"
                raise TypeError(f"quantization_config must have str keys, but it holds {held}.")
        
        # Create a copy to avoid modifying the original
        validated_config = config.copy()

        # Validate quantization type
        given_type = validated_config.get('type', '')
        qtype = _integer_text(given_type).lower()
        if qtype == 'int8':
            return self._validate_int8_config(validated_config, dim, expected_size,
                                              pending=pending)
        if qtype != 'pq':
            raise ValueError(f"Unsupported quantization type: {_setting_text(given_type)}. Supported types: 'pq' and 'int8'.")

        validated_config['type'] = 'pq'

        # The scalar scheme's key, refused here as the product quantized keys
        # are refused under 'int8', so a declaration carried over from the
        # other scheme is named rather than silently read as the default.
        if validated_config.get('scale') is not None:
            raise ValueError(
                "quantization_config names 'scale' under type 'pq', and 'scale' is read "
                "under type 'int8' alone. Drop it, or change type."
            )
        self._refuse_unread_keys(validated_config, 'pq', self._PQ_KEYS, ('scale',))

        # The engine refuses a dim it does not take before it reads this
        # config, so for such a dim every rule below stands aside and the
        # engine's refusal names dim.
        if not self._engine_takes(dim, self._ENGINE_MAX_DIM):
            return validated_config

        # Validate subvectors
        #
        # An unset subvectors is derived from the dimension. See
        # DEFAULT_SUBVECTOR_WIDTH for why the quantity that has to be held
        # steady is the compression ratio.
        subvectors = _as_integer(validated_config.get('subvectors'))
        subvectors_was_derived = subvectors is None
        if subvectors_was_derived:
            subvectors = self._default_subvectors(dim)
        if not isinstance(subvectors, int) or subvectors <= 0:
            raise ValueError(f"subvectors must be a positive integer, got {_integer_text(subvectors)}")
        
        if dim % subvectors != 0:
            raise ValueError(
                f"subvectors ({_integer_text(subvectors)}) must divide dimension ({dim}) evenly. "
                f"Consider using subvectors: {', '.join(map(str, self._suggest_subvector_divisors(dim)))}"
            )
        
        if subvectors > dim:
            raise ValueError(f"subvectors ({subvectors}) cannot exceed dimension ({dim})")
        
        validated_config['subvectors'] = subvectors
        
        # Validate bits per subvector
        bits = _as_integer(validated_config.get('bits'))
        if bits is None:
            bits = 8
        if not isinstance(bits, int) or bits < 1 or bits > 8:
            raise ValueError(f"bits must be an integer between 1 and 8, got {_integer_text(bits)}")
        
        validated_config['bits'] = bits
        
        # Calculate smart training size if not provided
        training_size = _as_integer(validated_config.get('training_size'))
        if training_size is None:
            training_size = self._calculate_smart_training_size(subvectors, bits)
        else:
            if not isinstance(training_size, int):
                raise ValueError(
                    f"training_size must be an integer, got {_repr_text(training_size)}, of type "
                    f"{type(training_size).__name__}."
                )
            if training_size < 1000:
                raise ValueError(f"training_size must be at least 1000 for stable k-means clustering, got {_integer_text(training_size)}")
        
        validated_config['training_size'] = training_size
        
        # Validate max training vectors if provided
        max_training_vectors = _as_integer(validated_config.get('max_training_vectors'))
        if max_training_vectors is not None:
            if not isinstance(max_training_vectors, int):
                raise ValueError(
                    f"max_training_vectors must be an integer, got {_repr_text(max_training_vectors)}, "
                    f"of type {type(max_training_vectors).__name__}."
                )
            if max_training_vectors < training_size:
                raise ValueError(
                    f"max_training_vectors ({_integer_text(max_training_vectors)}) must be >= "
                    f"training_size ({_integer_text(training_size)})"
                )
            validated_config['max_training_vectors'] = max_training_vectors
        
        # Validate storage mode
        given_mode = validated_config.get('storage_mode')
        storage_mode = 'quantized_only' if given_mode is None else _integer_text(given_mode).lower()
        valid_modes = {'quantized_only', 'quantized_with_raw'}
        if storage_mode not in valid_modes:
            raise ValueError(
                f"Invalid storage_mode: {_setting_text(given_mode)}. Supported modes: {', '.join(sorted(valid_modes))}"
            )
        
        validated_config['storage_mode'] = storage_mode

        # Calculate the memory usage and add its warnings to `pending`. It
        # returns whether this configuration never trains at its declared size,
        # which the storage mode warning below needs, because a mode warning
        # describing what a trained index holds describes a state an untrained
        # one never reaches.
        never_trains = self._check_memory_usage(validated_config, dim, expected_size,
                                                subvectors_was_derived, m=m, pending=pending)

        # Say what the mode is for, and what it costs.
        #
        # The graph has no copy of its own. A raw vector is held once, in a
        # store the graph is handed, and quantized_with_raw keeps that store and
        # adds the codes and the trained tables to it. Every term is an
        # addition, so the mode holds more than an unquantized index at every
        # record count and there is no break even to name.
        #
        # The figures below are exact from this configuration. A ratio needs the
        # graph's neighbour lists in the denominator and those are data
        # dependent; these two terms are not.
        #
        # The warning names the query cost as well as the memory, and the
        # memory is the smaller of the two: the mode is the only one that
        # reranks, a rerank fetches candidates in proportion to the record count
        # and rescores every one of them against a raw vector, and the traversal
        # has to be as wide as the fetch. So the search cost grows with the
        # record count where an unquantized search grows with its logarithm.
        # How deep the default fetch goes is a property of the caller's data
        # that create() cannot predict, which is why the sentence points at the
        # three keys that report it rather than quoting a number.
        #
        # Suppressed where the configuration never trains, because then no
        # codebook is built, no code is stored and the index holds exactly what
        # an unquantized one holds. _check_memory_usage has already said so, and
        # that is the problem to fix first.
        if storage_mode == 'quantized_with_raw' and not never_trains:
            fixed_mb = (self._fixed_quantization_bytes(dim, subvectors, bits)
                        / (1024 * 1024))
            pending.append(
                "storage_mode='quantized_with_raw' is the accuracy mode rather than "
                "the memory mode, and it costs query time as well as memory. It keeps "
                "a raw vector for every record as well as its code, so it holds "
                "everything an unquantized index holds and adds to it: "
                f"{2 * subvectors} bytes a record for the two copies of the code, and "
                f"{fixed_mb:.2f}MB of codebook and centroid distance table whatever "
                "the record count. No record count reverses that. It is also the only "
                "mode that reranks, and a rerank fetches candidates in proportion to "
                "the record count and rescores each one against a raw vector, so its "
                "search time grows with the record count where an unquantized search "
                "grows with the logarithm of it. How deep it fetches is a property of "
                "your data and is measured at training, so get_stats() is where it is "
                "reported, under rerank_default_fetch with rerank_requested_fetch and "
                "rerank_fetch_capped beside it. What the mode buys is accuracy. It "
                "rescores candidates against true vectors, it is the only mode where "
                "get_records() returns the raw vector it stored rather than a "
                "reconstruction, and it is the only route to "
                "'quantized_only' without re-adding every record. Use 'quantized_only' "
                "where memory is the constraint, and an unquantized index with "
                "ef_search raised where accuracy is. get_stats() reports what your own "
                "index holds, under total_memory_mb."
            )
        
        # Every key below is set above except max_training_vectors, which is
        # None where it was not given.
        validated_config.setdefault('type', 'pq')
        validated_config.setdefault('subvectors', self._default_subvectors(dim))
        validated_config.setdefault('bits', 8)
        validated_config.setdefault('max_training_vectors', None)
        validated_config.setdefault('storage_mode', 'quantized_only')

        return validated_config

    # The keys each scheme reads, in the order its refusal names them.
    _PQ_KEYS = ('type', 'subvectors', 'bits', 'training_size', 'max_training_vectors',
                'storage_mode')
    _INT8_KEYS = ('type', 'scale', 'training_size', 'max_training_vectors', 'storage_mode')

    @staticmethod
    def _refuse_unread_keys(config: Dict[str, Any], qtype: str, reads: tuple,
                            refused_apart: tuple) -> None:
        """Raise ValueError naming the first key of `config` that type `qtype`
        does not read, being one in neither `reads` nor `refused_apart`, the
        other scheme's keys, which the caller refuses in words of their own
        where they are not None. The engine reads named keys alone, so a key
        it does not read would change nothing."""
        for key in config:
            if key not in reads and key not in refused_apart:
                raise ValueError(
                    f"quantization_config holds the key '{key}', which type '{qtype}' does "
                    f"not read. Type '{qtype}' reads {', '.join(reads[:-1])} and {reads[-1]}."
                )

    # Records a scalar quantized index collects before it fits its scales.
    #
    # The scales are the largest magnitude a dimension reaches over the
    # sample, so what the sample has to see is the range of each dimension
    # rather than its shape.
    #: The default ``training_size`` of scalar quantization.
    DEFAULT_INT8_TRAINING_SIZE = 10_000

    def _validate_int8_config(self, config: Dict[str, Any], dim: int,
                              expected_size: Any = None, *,
                              pending: list) -> Dict[str, Any]:
        """
        Validate and normalize a scalar quantization configuration.

        The keys of the product quantized scheme are refused first, then the
        scale rule, the training size, its cap and the storage mode are held
        to the rules the engine applies, in that order, so the message a
        caller reads names the first rule the declaration broke.

        Args:
            config: A copy of the caller's configuration, with `type` `int8`
            dim: Vector dimension, unused by the rules but kept for symmetry
            expected_size: The declared record count, used only to warn where
                the index would never reach its training size
            pending: The list the warning of the configuration is added to.
                create() gives it once the engine has built the index.

        Returns:
            Validated and normalized configuration

        Raises:
            ValueError: If configuration is invalid
        """
        for key in ('subvectors', 'bits'):
            if config.get(key) is not None:
                raise ValueError(
                    f"quantization_config names '{key}' under type 'int8', and '{key}' is "
                    f"read under type 'pq' alone. Drop it, or change type."
                )
        self._refuse_unread_keys(config, 'int8', self._INT8_KEYS, ('subvectors', 'bits'))
        config['type'] = 'int8'

        given_scale = config.get('scale') or 'per_dimension'
        scale = _integer_text(given_scale).lower()
        if scale != 'per_dimension':
            raise ValueError(
                f"scale must be 'per_dimension', got {_setting_text(given_scale)}. A scalar quantized index "
                f"holds one scale a dimension, fitted as the largest magnitude seen in that "
                f"dimension over the training sample divided by 127."
            )
        config['scale'] = scale

        training_size = _as_integer(config.get('training_size'))
        if training_size is None:
            training_size = self.DEFAULT_INT8_TRAINING_SIZE
        elif not isinstance(training_size, int):
            raise ValueError(
                f"training_size must be an integer, got {_repr_text(training_size)}, of type "
                f"{type(training_size).__name__}."
            )
        elif isinstance(training_size, bool) or training_size < 1000:
            raise ValueError(f"training_size must be at least 1000, got {_integer_text(training_size)}")
        config['training_size'] = training_size

        max_training_vectors = _as_integer(config.get('max_training_vectors'))
        if max_training_vectors is not None:
            if not isinstance(max_training_vectors, int):
                raise ValueError(
                    f"max_training_vectors must be an integer, got {_repr_text(max_training_vectors)}, "
                    f"of type {type(max_training_vectors).__name__}."
                )
            if isinstance(max_training_vectors, bool) or max_training_vectors < training_size:
                raise ValueError(
                    f"max_training_vectors ({_integer_text(max_training_vectors)}) must be >= "
                    f"training_size ({_integer_text(training_size)})"
                )
            config['max_training_vectors'] = max_training_vectors

        given_mode = config.get('storage_mode')
        storage_mode = 'quantized_only' if given_mode is None else _integer_text(given_mode).lower()
        if storage_mode == 'quantized_with_raw':
            raise ValueError(
                "storage_mode='quantized_with_raw' is not available under type 'int8'. The "
                "mode exists to rerank a page against the raw vectors it keeps, and a scalar "
                "quantized graph ranks close to a raw graph, so a raw vector kept beside "
                "every row would cost four bytes a value to recover the little recall the "
                "codes lose. Use 'quantized_only', or a raw index with ef_search raised "
                "where that recall matters."
            )
        if storage_mode != 'quantized_only':
            raise ValueError(
                f"Invalid storage_mode: {_setting_text(given_mode)}. Under type 'int8' the one mode is quantized_only"
            )
        config['storage_mode'] = storage_mode

        # An index whose declared size never reaches training_size never fits
        # its scales, holds every record raw exactly as an unquantized index
        # does, and gains nothing; the same warning the product quantized
        # scheme gives.
        # A value the engine refuses declares no size, so the warnings that
        # derive from it stand aside and the engine's refusal names it.
        declared_size = (
            expected_size
            if isinstance(expected_size, int) and not isinstance(expected_size, bool)
            and self._engine_takes(expected_size, self._ENGINE_MAX_EXPECTED_SIZE)
            else None
        )
        if declared_size is not None and declared_size < training_size:
            pending.append(
                f"expected_size={expected_size} is below "
                f"training_size={_integer_text(training_size)}, so training will never trigger "
                f"at the declared size and quantization will never engage. Raise "
                f"expected_size if the estimate is low, lower training_size, or "
                f"drop quantization_config."
            )

        config.setdefault('max_training_vectors', None)
        return config

    def _calculate_smart_training_size(self, subvectors: int, bits: int) -> int:
        """
        Calculate optimal training size based on quantization parameters.

        Args:
            subvectors: Number of subvectors
            bits: Bits per subvector

        Returns:
            Recommended training size for stable k-means clustering
        """
        # The rate is stated per centroid because the codebook is one k-means
        # per subvector over 2^bits centroids, so what decides whether a
        # centroid is fitted or guessed is how many points fall to it. At the
        # default of 8 bits the floor governs and the effective rate is 39
        # points per centroid.
        centroids_per_subvector = 2 ** bits
        min_samples_per_centroid = 20

        statistical_minimum = centroids_per_subvector * min_samples_per_centroid

        # Practical bounds
        reasonable_minimum = 10000    # The default's floor, for diversity
        reasonable_maximum = 200000   # Diminishing returns beyond this point

        return min(max(statistical_minimum, reasonable_minimum), reasonable_maximum)

    
    def _suggest_subvector_divisors(self, dim: int) -> list[int]:
        """Return valid subvector counts that divide the dimension evenly (up to 32)."""
        return [i for i in range(1, min(33, dim + 1)) if dim % i == 0]

    # Dimensions covered by one subvector at the default.
    #
    # The compression ratio is dim * 4 / subvectors, and dim / subvectors is the
    # subvector width, so the ratio is exactly four times the width. A fixed
    # subvector count is therefore a fixed code length and a ratio that moves
    # with the dimension. A count of 8 gives 32x at dim 64, 128x at 256, 384x at
    # 768 and 768x at 1,536, so one count lands a caller in a different
    # accuracy regime for every embedding model.
    #
    # A fixed width holds the ratio at four times the width whatever the
    # dimension. A width of 32 is 128x, which the default gives wherever
    # dim / 32 is a whole count between the floor and the ceiling below.
    #
    # A lower ratio needs a shallower fetch and pays more per candidate, and it
    # costs memory and build time, so the default leaves that trade to the
    # caller, who makes it by passing subvectors.
    #: The default ``subvectors`` aims for groups of this many values.
    DEFAULT_SUBVECTOR_WIDTH = 32

    # Floor on the derived count. A code is one byte per subvector, so a small
    # count is a small code space, and at 2 subvectors of 8 bits there are only
    # 65,536 distinct codes for the whole corpus. Eight is 256^8, which is far
    # beyond any corpus, so the floor costs nothing above it. It binds below dim
    # 256, where it holds the ratio under 128x rather than at it.
    #: The smallest default ``subvectors``, where a divisor of ``dim``
    #: allows it.
    DEFAULT_SUBVECTOR_FLOOR = 8

    # Ceiling on the derived count, because the centroid distance table is
    # subvectors * 2^bits * (2^bits - 1) / 2 * 4 bytes and the graph build does
    # one table lookup per subvector per comparison, so both grow linearly in
    # the subvector count. It binds above dim 6,144.
    #: The largest default ``subvectors``.
    DEFAULT_SUBVECTOR_CEILING = 192

    @staticmethod
    def _fixed_quantization_bytes(dim: int, subvectors: int, bits: int) -> int:
        """The codebook and the centroid distance table a trained quantizer
        holds whatever the record count, in bytes.

        The codebook is one centroid set per subvector, each of `2 ** bits`
        centroids of `dim // subvectors` float32, so `subvectors` cancels and
        the codebook is `2 ** bits * dim * 4`. The centroid distance table is
        the strict upper triangle of the pairwise distances within a subvector,
        being `subvectors * k * (k - 1) / 2` float32 for `k` centroids, because
        the matrix is symmetric with a zero diagonal.

        Both `_check_memory_usage` and the `quantized_with_raw` warning price
        this, which is why it is a method rather than two copies of the same
        arithmetic.
        """
        k = 2 ** bits
        return k * dim * 4 + subvectors * (k * (k - 1) // 2) * 4

    # The bytes of an ID that the record count of the memory warning allows
    # for. A UUID written as text is 36 bytes.
    _WARNED_ID_BYTES = 36

    @staticmethod
    def _bytes_over_raw(records: int, dim: int, subvectors: int, bits: int,
                        id_bytes: int) -> int:
        """The bytes that a trained `quantized_only` index of `records` records
        holds beyond an unquantized index, below zero where it holds less.

        These are the terms of total_memory_mb that differ between the two. An
        unquantized record holds its vector, `dim * 4` bytes. A quantized one
        holds its code of `subvectors` bytes in the graph, and a second one in
        a hash table with the text of its ID, `id_bytes`. The table has a power
        of two of buckets, at most seven eighths of them full, and takes 49
        bytes a bucket and 16 more. The quantizer holds the codebook, with a
        header of 24 bytes for each centroid and each subvector, the centroid
        distance table, and the norm of each centroid as a float32.
        """
        k = 2 ** bits
        quantizer = (VectorDatabase._fixed_quantization_bytes(dim, subvectors, bits)
                     + subvectors * (24 + k * (24 + 4)))
        buckets = 8
        while buckets // 8 * 7 < records:
            buckets *= 2
        return quantizer + buckets * 49 + 16 + records * (2 * subvectors + id_bytes - dim * 4)

    @classmethod
    def _saves_memory_from(cls, dim: int, subvectors: int, bits: int) -> Optional[int]:
        """The least record count from which a trained `quantized_only` index
        reports a lower total_memory_mb than an unquantized index, there and at
        every larger count, with IDs of up to `_WARNED_ID_BYTES`, or None where
        there is none.

        The hash table of `_bytes_over_raw` doubles as it fills, so an index can
        hold less at one count and more at a larger one. Just after it doubles
        the table costs 112 bytes a record, so where a record saves no more than
        that the index holds more after every doubling.
        """
        saved = dim * 4 - 2 * subvectors - cls._WARNED_ID_BYTES
        if saved <= 112:
            return None

        def over(records: int) -> int:
            # total_memory_mb has two decimals, so 0.01MB is the least that a
            # lower one is lower by.
            return (cls._bytes_over_raw(records, dim, subvectors, bits, cls._WARNED_ID_BYTES)
                    + 1024 * 1024 // 100 + 1)

        # Each size of the table, from the first, until the index holds less at
        # every count of one, as it then does at every count of the next.
        count, buckets = 1, 8
        while over(buckets // 16 * 7 + 1) > 0:
            most = buckets // 8 * 7
            spare = -over(most)
            count = most + 1 if spare < 0 else most - spare // saved
            buckets *= 2
        return count

    def _default_subvectors(self, dim: int) -> int:
        """The subvector count an unset `subvectors` resolves to.

        `dim / DEFAULT_SUBVECTOR_WIDTH`, clamped to the floor and the ceiling,
        and snapped to a divisor of `dim` because the validator requires one.
        Divisors outside the clamp are excluded rather than merely made
        unattractive, since a tie could otherwise land outside it. A tie inside
        it takes the larger of the two, which is the more accurate.
        """
        target = min(max(round(dim / self.DEFAULT_SUBVECTOR_WIDTH),
                         self.DEFAULT_SUBVECTOR_FLOOR),
                     self.DEFAULT_SUBVECTOR_CEILING)

        divisors = set()
        i = 1
        while i * i <= dim:
            if dim % i == 0:
                divisors.add(i)
                divisors.add(dim // i)
            i += 1

        allowed = [d for d in sorted(divisors)
                   if self.DEFAULT_SUBVECTOR_FLOOR <= d <= self.DEFAULT_SUBVECTOR_CEILING]

        # A dimension below the floor, or one whose only divisors fall outside
        # the clamp, has nothing to pick from. Fall back to every divisor no
        # larger than the ceiling.
        if not allowed:
            allowed = [d for d in sorted(divisors) if d <= self.DEFAULT_SUBVECTOR_CEILING]

        return min(allowed, key=lambda d: (abs(d - target), -d))
    




    def _check_memory_usage(self, config: Dict[str, Any], dim: int,
                            expected_size: Any = None,
                            subvectors_was_derived: bool = False, *, m: Any,
                            pending: list) -> bool:
        """
        Add to `pending` the warnings of the fixed memory and the compression
        the configuration implies.

        Returns whether the declared size is below `training_size`, so that the
        caller can suppress a warning describing a trained index.

        Every figure here is fixed by the configuration and by the declared
        expected_size. Nothing that depends on the record count the index
        actually reaches belongs here, because create() does not know it.
        get_stats() reports the record dependent figures.

        Args:
            config: Validated quantization configuration
            dim: Vector dimension
            expected_size: The declared record count, or None to skip the
                check that the index reaches training_size and the break even
                check. A value the engine refuses is read as None.
            subvectors_was_derived: Whether subvectors was derived from dim,
                which holds the compression warning to
                4 * DEFAULT_SUBVECTOR_WIDTH rather than to 50.
            m: The graph degree, which with dim decides how many records a graph
                has room for at creation. A non-integer skips the break even
                check.
            pending: The list each warning is added to. create() gives them
                once the engine has built the index, at the line of the caller
                that called create().
        """
        subvectors = config['subvectors']
        bits = config['bits']
        training_size = config['training_size']
        storage_mode = config.get('storage_mode', 'quantized_only')
        sub_dim = dim // subvectors

        # The codebook is one centroid set per subvector, each of 2^bits
        # centroids of sub_dim float32. Since sub_dim is dim // subvectors,
        # subvectors cancels and the size is 2^bits * dim * 4 bytes.
        num_centroids_per_subvector = 2 ** bits
        total_centroids = subvectors * num_centroids_per_subvector
        centroid_bytes = total_centroids * sub_dim * 4
        centroid_memory_mb = centroid_bytes / (1024 * 1024)

        # Graph construction reads a table of the squared distance between every
        # pair of centroids within a subvector. The matrix is symmetric and its
        # diagonal is zero, so only the strict upper triangle is held, being
        # subvectors * k * (k - 1) / 2 float32 for k centroids. That is 0.996MB
        # at 8 subvectors of 8 bits. It is built at training and it is usually
        # the larger of the two fixed costs, so the warnings below count it
        # beside the codebook.
        k = num_centroids_per_subvector
        sdc_bytes = subvectors * (k * (k - 1) // 2) * 4
        sdc_memory_mb = sdc_bytes / (1024 * 1024)
        fixed_bytes = self._fixed_quantization_bytes(dim, subvectors, bits)
        assert fixed_bytes == centroid_bytes + sdc_bytes
        fixed_memory_mb = fixed_bytes / (1024 * 1024)

        # A code is one byte per subvector whatever bits is, so this is the size
        # of a code against the size of the vector it replaces. It is not the
        # ratio between the two storage modes and it is not the memory an index
        # saves, both of which depend on the record count.
        original_bytes_per_vector = dim * 4  # float32
        compressed_bytes_per_vector = subvectors  # 1 byte per subvector code
        compression_ratio = original_bytes_per_vector / compressed_bytes_per_vector

        # An index whose declared size never reaches training_size never
        # trains, so quantization never engages at all. It holds every record
        # raw exactly as an unquantized index does, pays no fixed cost, and
        # gains nothing. The memory warnings below describe the trained state,
        # which this configuration never reaches at its declared size, so this
        # one replaces them.
        # A value the engine refuses declares no size, so the warnings that
        # derive from it stand aside and the engine's refusal names it.
        declared_size = (
            expected_size
            if isinstance(expected_size, int) and not isinstance(expected_size, bool)
            and self._engine_takes(expected_size, self._ENGINE_MAX_EXPECTED_SIZE)
            else None
        )
        never_trains = declared_size is not None and declared_size < training_size
        if never_trains:
            pending.append(
                f"expected_size={expected_size} is below "
                f"training_size={_integer_text(training_size)}, so training will never trigger "
                f"at the declared size and quantization will never engage. Raise "
                f"expected_size if the estimate is low, lower training_size, or "
                f"drop quantization_config."
            )

        # Whether an index of the declared size holds more than an unquantized
        # one whatever its IDs are, which the shortest IDs decide.
        #
        # A graph asks for room for every declared record at creation, up to
        # RESERVE_BYTES in crates/core/src/graph/mutable/mod.rs, 2^27 bytes. The
        # links of the two graphs cost the same, so _bytes_over_raw leaves them
        # out, and that holds where both graphs have room for every declared
        # record. A record of an unquantized graph takes at most
        # dim * 4 + 8 * m + 106 bytes.
        #
        # quantized_with_raw keeps the vector of each record and adds to it, so
        # it holds more at every count, and the warning that names the mode says
        # so.
        cannot_pay = (
            storage_mode == 'quantized_only'
            and declared_size is not None
            and not never_trains
            and isinstance(m, int)
            and declared_size * (original_bytes_per_vector + 8 * m + 106) <= 2 ** 27
            and self._bytes_over_raw(declared_size, dim, subvectors, bits, 0) >= 0
        )

        if cannot_pay:
            count = self._saves_memory_from(dim, subvectors, bits)
            if count is None:
                outcome = (
                    f"with subvectors={subvectors} at dim={dim} there is no record count from "
                    f"which it stays smaller. Use a quantization_config of type 'int8', or drop "
                    f"quantization_config."
                )
            else:
                outcome = (
                    f"it saves memory from {count} records, with IDs of up to "
                    f"{self._WARNED_ID_BYTES} bytes. Raise expected_size if the estimate is low, "
                    f"or drop quantization_config."
                )
            pending.append(
                f"This quantization configuration will use more memory than an "
                f"unquantized index at expected_size={expected_size}. It holds "
                f"{fixed_memory_mb:.2f}MB of codebook and centroid distance table "
                f"whatever the record count, and {outcome}"
            )

        # Warn about large fixed memory, but only where the configuration does
        # pay and does train, since the warnings above already cover the other
        # cases. At most one of the three fires.
        #
        # At dim 1536 with 512 subvectors of 8 bits the fixed memory is 65.2MB,
        # which is above the threshold of 50MB.
        if fixed_memory_mb > 50 and not cannot_pay and not never_trains:
            pending.append(
                f"Large fixed quantization memory: {fixed_memory_mb:.1f}MB, being "
                f"{centroid_memory_mb:.1f}MB of centroids and {sdc_memory_mb:.1f}MB of "
                f"centroid distance table. This is held whatever the record count. "
                f"Reduce bits ({bits}) to lower both, or subvectors ({subvectors}) to "
                f"lower the table."
            )

        # subvectors is validated at no more than dim, so the ratio is at least
        # dim * 4 / dim, which is exactly 4 and never below it. Raising
        # subvectors lowers the ratio rather than raising it.

        # Warn about extremely high compression. The ratio is dim * 4 /
        # subvectors, so only subvectors moves it. bits sets the centroid count
        # and leaves the code at one byte per subvector, so it does not.
        #
        # A derived subvectors is held to 4 * DEFAULT_SUBVECTOR_WIDTH, the
        # ratio the default is measured at, rather than to the threshold a
        # given one is held to, since that threshold would have create() warn
        # about its own default at every common embedding dimension. Past the
        # measured ratio the snap to a divisor or the clamp has moved the
        # default off the measured choice, and the warning holds for it as for
        # a given value.
        threshold = 4 * self.DEFAULT_SUBVECTOR_WIDTH if subvectors_was_derived else 50
        if compression_ratio > threshold:
            pending.append(
                f"Very high compression ratio: {compression_ratio:.1f}x may significantly impact recall quality. "
                f"Increase subvectors ({subvectors}) to lower it, at the cost of memory and build time."
            )

        return never_trains

    @classmethod
    def available_index_types(cls) -> list[str]:
        """List the index types that ``create()`` takes.

        Returns:
            list[str]: The name of each type, as ``index_type`` takes it.

        Example:
            >>> from zeusdb_vector_database import VectorDatabase
            >>> VectorDatabase.available_index_types()
            ['hnsw']
        """
        return sorted(cls._index_types.keys())
    