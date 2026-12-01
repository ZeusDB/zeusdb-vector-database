"""
vector_database.py

Factory for creating vector indexes with support for multiple types and quantization.
Currently supports HNSW (Hierarchical Navigable Small World) with extensible design.
"""
import operator
from typing import Dict, Any, Optional
from ._engine import _create_hnsw_index
# Index types are registered in _index_types and dispatched in _build_index.

# A _MemoryInfo TypedDict used to sit here, describing a __memory_info__ entry
# _check_memory_usage wrote into the config. Its only reader took the
# compression ratio out of it and printed it as a memory multiplier, which it
# is not. With that reader gone the entry was written and never read, and
# create() stripped it before the config reached Rust, so it is gone too.


def _integer_text(value: Any) -> str:
    """`value` as a refusal or a warning writes it: as str() writes it, or,
    for an integer str() refuses to write, by its count of bits. Python
    refuses to write an integer past its limit on the digits of an integer
    string, so the words name such a value whatever its size."""
    try:
        return str(value)
    except ValueError:
        if isinstance(value, int):
            return f"an integer of {value.bit_length()} bits"
        raise


def _setting_text(value: Any) -> str:
    """`value` as a refusal quotes a setting it does not take: as str()
    writes it, lower cased as the setting is read and in single quotes, or,
    for an integer str() refuses to write, by its count of bits with no
    quotes, since those words are not the value."""
    try:
        return f"'{str(value).lower()}'"
    except ValueError:
        return _integer_text(value)


class VectorDatabase:
    """
    Factory for creating various types of vector indexes with optional quantization.
    Each index type is registered in _index_types and built in _build_index.
    """

    # Index type name to a one line description. Deliberately not a mapping to
    # a constructor. A registry that held one would hand a user a way to build
    # an index without the defaults create() applies, which is the second
    # construction path this factory exists to prevent.
    # One entry, and the two commented placeholders that used to sit beside it
    # are gone. A registry holding a commented line is a promise, and this one
    # was not costed: everything except the graph seam is a method on
    # HNSWIndex, so a second index type is a very large piece of work and
    # nothing has established what it would buy. If one is ever built it can be
    # added then, and a reader is better served by a registry that describes
    # what exists.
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
        """Whether the engine takes `value` for an argument from 1 to `ceiling`.

        The engine reads the argument through `__index__`, as
        `operator.index` does, and refuses a value below zero, zero and one
        above `ceiling`, before it reads the quantization config.
        """
        try:
            number = operator.index(value)
        except TypeError:
            return False
        return 1 <= number <= ceiling

    @staticmethod
    def _build_index(index_type: str, **kwargs) -> Any:
        """Dispatch to the extension factory for the requested index type."""
        if index_type == "hnsw":
            return _create_hnsw_index(**kwargs)
        raise ValueError(f"No builder registered for index type '{index_type}'")

    @staticmethod
    def _default_m(expected_size: Any) -> int:
        """Graph degree for an index of this declared size.

        A fixed m of 16 was adequate up to about 25,000 records and clearly
        inadequate above it. On clustered 768 dimensional data at the default
        search width, recall at 10 was 1.0000 at 10,000 records, 0.9475 at
        50,000 and 0.8025 at 100,000. At m 32 the same three cells are 1.0000,
        0.9985 and 0.9870, and no search width recovers what m 16 loses.
        Raising m is not free, so the ladder only pays where it buys something:
        at 10,000 records m 16 already returns 1.0000 and m 32 would cost 1.10x
        the memory and 1.30x the build time for nothing.

        The ladder stops at 32 because that is where the measurements stop. At
        100,000 records m 64 bought 0.0060 recall over m 32 for 1.55x the build
        time. An index well past 250,000 records may want 64, but nothing here
        measured that, so it is left to the caller rather than guessed at.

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
    def _warn_if_selection_disabled(m: Any, ef_construction: Any) -> None:
        """Warn where ef_construction switches the neighbour selection heuristic off at layer zero.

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
        component visited. Measured at m 8 over 2,000 records, mean layer zero
        out-degree is 16.000 at ef_construction 16 with every node at the cap,
        and 7.170 at ef_construction 17 with 6.5 percent of nodes at it, so the
        flip lands exactly on `2 * m` and needs no margin. That measurement is
        `neighbour_selection_threshold_is_twice_m` in the Rust guard tests.

        The threshold is therefore `ef_construction <= 2 * m` and the warning
        carries no slack. Slack would claim something the source does not say
        and would fire on m 64 with the default ef_construction, which measured
        higher recall on real embeddings than the default m of 32 does.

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

        import warnings
        warnings.warn(
            f"ef_construction={ef_construction} is not greater than 2*m={budget}, "
            f"so the neighbour selection heuristic does not run at layer zero. Layer zero "
            f"insertion keeps every candidate the construction search returns, in "
            f"distance order, and prunes none of them. {remedy}, to run it.",
            UserWarning,
            stacklevel=3
        )

    def __init__(self):
        """Initialize the vector database factory."""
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

    def create(self, index_type: str = "hnsw", quantization_config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        """
        Create a vector index of the specified type with optional quantization.

        Args:
            index_type: The type of index to create. Case insensitive, and
                "hnsw" is the only one, which available_index_types() reports.
            quantization_config: Optional quantization configuration dictionary
            **kwargs: Parameters specific to the chosen index type (validated by Rust backend)

            For "hnsw", supported parameters are:
                - dim (int): Vector dimension. **Required**, and the only
                  required parameter. It has to equal the width of the vectors
                  you will add, since an index built at any other width rejects
                  every one of them. It defaulted to 1536 up to 0.7.0, which
                  silently built an index sized for one vendor's model family.
                - space (str): Distance metric, one of 'cosine', 'l2', 'l1' or
                  'dot' (default: 'cosine'). 'dot' is the inner product, and
                  search() reports it as 1 - dot so that lower stays better;
                  see the README. It does not normalise what you add. Neither
                  'dot' nor 'l1' can be combined with a quantization_config of
                  type 'pq'. A product quantized graph works from tables of
                  squared L2 distances to the codebook, the codebook cannot
                  rank by an inner product, and the L1 tables and codebook
                  that would serve 'l1' were measured and rank below what
                  quantized 'l2' reaches; the README records both
                  measurements. 'cosine' and 'l2' are served, and a quantized
                  index of either reports a score on the same scale a raw
                  index of that space reports. A quantization_config of type
                  'int8' takes all four spaces, since its kernel applies the
                  space's own arithmetic to the decoded values with no table
                  between them; measured at 100,000 records it sits between
                  0.017 and 0.039 of recall at 10 below a raw index under
                  'dot' and 'l1', against 0.006 to 0.018 under 'cosine' and
                  'l2'.
                - m (int): The most links a node keeps per layer, twice that at
                  layer zero (min: 2, max: 256). Defaults
                  to 16 up to an expected_size of 25,000 and 32 above it. A graph
                  too sparse for the record count loses recall that no search
                  width recovers and no add() revises m, so set expected_size
                  honestly or set m directly. index.rebuild(m=...) changes it
                  afterwards, at the cost of a full rebuild. The floor is 2
                  because at 1 the layer scale is infinite and the graph is
                  degenerate.
                - ef_construction (int): Width of the candidate search each
                  insertion runs (default: 200, max: 4,096). It sets the supply the
                  neighbour selection draws from, and m caps how much of it is
                  kept. Build time is linear in it above 100.
                  Recall at 10 plateaus at 100 on SIFT and at 200 on OpenAI
                  embeddings, and on GloVe raising ef_search on the graph
                  already built buys more than raising this. create() warns
                  where this is at or below 2 * m.
                  index.rebuild(ef_construction=...) changes it afterwards, at
                  the cost of a full rebuild.
                - expected_size (int): Expected number of vectors (default: 10000,
                  max: 100,000,000). Also selects the default m, see above. It is
                  a capacity hint rather than a limit, and an index that grows
                  past twice its declaration logs a warning.
                - indexed_fields (list[str]): Metadata fields this index builds a
                  column for, so that a search filtering on them does not have to
                  read every record. Empty by default, which is what every index
                  did before this existed. Up to 32 names, each a metadata field
                  name, no duplicates, and none of "$and", "$or" or "$not", which
                  are filter keys rather than fields.
                - sparse (dict): A sparse vector space beside the dense one,
                  which a record fills under `sparse` in add() with term ids
                  and weights, or, where the space has a text layer, under
                  `text` with a string and under nothing else, and which
                  query() asks with a sparse or a text arm the same way. None
                  by default, which is an index holding the dense
                  space alone, as every index did before this existed. The
                  mapping's keys are the fields a saved directory records for
                  the space, so a declaration and its config.json spell them
                  the same way:
                    - name (str): The space's name, which is the directory its
                      artefacts are saved under. Default "sparse". It is one
                      folder name every system holds: not empty, not "." or
                      "..", with no slash or backslash, none of : * ? " < > |
                      and no character below U+0020 or lone surrogate, no
                      dot or space at its end, at most 255 bytes in UTF-8,
                      and not a name Windows keeps for a device, such as
                      "nul" or "con".
                    - weighting: The scoring rule. "dot" scores the product of
                      the stored weight and the query weight summed over the
                      shared term ids, and is the default where the space takes
                      term ids alone. "bm25" reads every stored weight as a
                      term frequency and weights a query term by its rarity
                      over the corpus at the moment of the query, so it takes
                      whole numbers above zero alone, and is the default where
                      a tokenizer is declared, since a text layer stores term
                      counts; as a dict, {"type": "bm25", "k1": 1.2,
                      "b": 0.75} sets its two parameters, k1 finite, at least
                      zero and at most 2^40, and b between zero and one. A
                      key the weighting does not read is refused, naming the
                      keys it reads.
                    - unlink: What a removal does to the record's postings,
                      "lazy" (default), "strand" or "eager".
                    - lazy_threshold_percent (int): The dead share of a
                      postings list above which a lazy unlink rewrites it.
                      Default 10.
                    - tokenizer: Declares the text layer. "simple" is the
                      built-in tokenizer, which splits where a character is
                      neither a letter nor a digit and lowercases, and knows no
                      language. A callable is a tokenizer of your own, taking
                      the text as a str and returning an iterable of str, one
                      per term in order with every repeat. A directory saved
                      from such an index records the tokenizer as external and
                      opens only through load(path, tokenizer=<the callable>).
                  A directory saved from an index holding a sparse space
                  lists sparse among the features its manifest records, and
                  text as well where the space takes text.

                  A filter naming only declared fields is answered from the
                  columns. A filter naming anything else returns exactly the same
                  records and reads records' metadata to do it, which costs about
                  250 nanoseconds a record. Declaring a field is not required and
                  nothing becomes unfilterable by being left out.

                  What it costs is four bytes a record for a field with few
                  distinct values. A field whose value differs on nearly every
                  record is held a second time in full, so declare the fields you
                  filter on rather than every field you store.

            Quantization config format, product quantization:
                {
                    'type': 'pq',              # 'pq' (Product Quantization) or 'int8' (scalar), see below
                    'subvectors': 24,          # Number of subvectors (must divide dim evenly).
                                               # Default: dim / 32 clamped to 8..192 and snapped to
                                               # a divisor of dim
                    'bits': 8,                 # Bits per subvector (1-8, controls centroids, default: 8)
                    'training_size': None,     # Records collected before training (default 10000)
                    'max_training_vectors': None,  # Optional, at least training_size; training uses training_size records
                    'storage_mode': 'quantized_only' # 'quantized_only' for memory, 'quantized_with_raw' for accuracy
                }

            Quantization config format, scalar quantization:
                {
                    'type': 'int8',
                    'scale': 'per_dimension',  # The one scale rule this build fits (default)
                    'training_size': None,     # Records collected before the scales are fitted (default 10000)
                    'max_training_vectors': None,  # Optional, at least training_size; fitting uses training_size records
                    'storage_mode': 'quantized_only' # The one mode a scalar index takes
                }

            Note on 'int8': once its scales are fitted, every value is held as
            one signed byte, decoded through one scale per dimension, so a
            record costs dim bytes, plus four under 'cosine', against dim * 4
            raw. The graph scores against the decoded values inside the
            distance, so all four spaces are served. A value its byte cannot
            hold is clipped rather than refused; get_stats() counts such
            values under quantization_saturated_values. Measured on this
            engine's own corpora at 100,000 records, a scalar index sits
            between 0.006 and 0.018 of recall at 10 below a raw index and
            searches no slower, and it holds about a third of what a raw
            index holds at 100 dimensions and a fifth at 1,536.
            'quantized_with_raw' is refused for it, and 'subvectors' and
            'bits' are refused under it as 'scale' is refused under 'pq'.
            get_records() returns the decoded vector once fitted, at unit
            length under 'cosine'.

            Note: Product quantization replaces each vector with a code of one byte per
            subvector, so the code is dim * 4 / subvectors smaller than the vector.
            'quantized_only' is the memory mode and 'quantized_with_raw' is the
            accuracy mode. A raw vector is held once, in a store the graph is
            handed rather than owns. 'quantized_only' replaces it with a code and
            holds a second code in the map keyed by external id, saving
            dim * 4 - 2 * subvectors bytes a record against a codebook and a
            centroid distance table held whatever the record count.
            'quantized_with_raw' keeps the raw vector and adds both codes and
            both tables to it, so it holds more than an unquantized index at
            every record count and has no break even.
            Under 'quantized_only' the records collected for training are held at
            full width only until training completes, then released. get_stats()
            reports the codes, the raw vectors, the codebook, the centroid
            distance table, the graph and the hash tables that find a record,
            and sums them under total_memory_mb. Every one of those keys prices
            the capacity its structure asked the allocator for, so the sum is
            the request rather than what the process holds, and either can be
            the larger. reserved_memory_mb is the part of the request no record
            has been written into, which is committed and not resident, so
            total_memory_mb minus reserved_memory_mb is what the index has
            written and the resident set sits above that by whatever the
            allocator adds per block. reserved_memory_mb is also exactly what
            shrink_to_fit() would hand back. Recall falls sharply,
            not slightly. Only 'quantized_with_raw' can recover it, by reranking
            against the raw vectors it keeps, and that rerank costs query time
            in proportion to the record count. Training triggers automatically
            on the first .add() call that reaches the training_size threshold,
            and for 'quantized_with_raw' it also measures how far a search has
            to over-fetch before reranking, on the training records themselves.
            get_stats() reports that measurement under the rerank_ keys, the
            fetch it asks for at the current record count under
            rerank_requested_fetch, the bound that request is held under as
            rerank_fetch_ceiling, whether the bound changed it as
            rerank_fetch_capped, and the fetch a search actually performs under
            rerank_default_fetch.

        Returns:
            An instance of the created vector index.

        Examples:
            # HNSW index with defaults (no quantization)
            vdb = VectorDatabase()
            index = vdb.create("hnsw", dim=1536)
            
            # HNSW index with Product Quantization (default training size)
            quantization_config = {
                'type': 'pq',
                'subvectors': 8,
                'bits': 8
            }
            index = vdb.create(
                index_type="hnsw", 
                dim=1536, 
                quantization_config=quantization_config
            )
            
            # Accuracy-weighted configuration with manual training size
            longer_code_config = {
                'type': 'pq',
                'subvectors': 16,         # More subvectors = longer code, lower ratio, better accuracy
                'bits': 6,                # Fewer bits = fewer centroids, smaller codebook and table
                'training_size': 75000,    # Override the default
                'storage_mode': 'quantized_only'  # Drop raw vectors once training completes
            }
            index = vdb.create(
                index_type="hnsw",
                dim=1536,
                quantization_config=longer_code_config,
                expected_size=1000000     # Large dataset
            )

        Raises:
            TypeError: If dim is missing, a parameter is of the wrong type, or a
                keyword is not one the index type takes.
            ValueError: If index_type is not supported, a parameter breaks the
                rules above, or the quantization config is invalid.
            OverflowError: If dim, m, ef_construction, expected_size,
                training_size or max_training_vectors lies outside the signed
                64 bit range.
            RuntimeError: If the call fails inside the engine.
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
        # It defaulted to 1536 up to 0.7.0, so vdb.create("hnsw") built a
        # 1,536 wide index and then rejected every vector of any other width
        # with a dimension mismatch, reporting the mistake at the add rather
        # than at the call that made it. There is no safe default: a width
        # is either declared or inferred from the first batch, and this
        # engine declares it.
        #
        # There is no value that could be right. Every other default here is
        # either measured on this index's own data or right for the large
        # majority of callers, and 1536 is right only for one vendor's one
        # model family. TypeError rather than ValueError, because this is a
        # missing argument and that is what Python raises for one.
        if index_type == "hnsw" and 'dim' not in kwargs:
            raise TypeError(
                "create() requires 'dim', the width of the vectors this index will hold. "
                "There is no default because dim has to equal the width your embedding "
                "model produces, and an index built at any other width rejects every "
                "vector you add to it. Read it off one embedding with len(vector), or "
                "pass the width your model documents, for example dim=1536 for OpenAI "
                "text-embedding-3-small or dim=768 for most sentence-transformers models."
            )

        # Centralize dim early to ensure consistency
        dim = kwargs['dim']

        # The declared filterable fields, checked against the caller's argument
        # before anything else runs. Absent and None both mean no declaration,
        # which is what an index carried before this parameter existed.
        if kwargs.get("indexed_fields") is None:
            kwargs.pop("indexed_fields", None)
        else:
            kwargs["indexed_fields"] = self._validate_indexed_fields(kwargs["indexed_fields"])
        
        # Apply index-specific defaults
        #
        # Before the quantization validation rather than after it, because that
        # validation now needs expected_size to decide whether the fixed memory
        # quantization costs can be repaid. The default of 10,000 has to be in
        # place by then, since an unset expected_size is the case where the
        # answer is most often no.
        if index_type == "hnsw":
            # No dim default here. It is required above, and `space` keeps its
            # default because cosine is right for every normalised text
            # embedding, which is the dominant case, where no single dimension
            # is right for more than one model family.
            kwargs.setdefault("space", "cosine")
            kwargs.setdefault("ef_construction", 200)
            kwargs.setdefault("expected_size", 10000)
            # After expected_size, since the graph degree is derived from it.
            kwargs.setdefault("m", self._default_m(kwargs["expected_size"]))
            # After both, since the pair is what decides it. No default
            # combination reaches it: the default m is 16 or 32, so the budget
            # is 32 or 64, and the default ef_construction of 200 clears both.
            self._warn_if_selection_disabled(kwargs["m"], kwargs["ef_construction"])

        # Validate and process quantization config
        if quantization_config is not None:
            quantization_config = self._validate_quantization_config(
                quantization_config, dim, kwargs.get("expected_size")
            )

        # Always pass quantization_config parameter
        if quantization_config is not None:
            # Remove keys with None values and internal keys
            clean_config = {k: v for k, v in quantization_config.items() if not k.startswith('_') and v is not None}
        else:
            clean_config = None

        # What the builder raises reaches the caller as it is: ValueError for a
        # value its rules refuse and TypeError for a value of the wrong type or
        # a keyword it does not take, in the engine's words.
        return self._build_index(index_type, quantization_config=clean_config, **kwargs)


    def load(self, path: str, tokenizer: Any = None, durability: Optional[str] = None,
             interval_ms: Optional[int] = None, checkpoint_only: bool = False,
             repair: bool = False) -> Any:
        """
        Load a previously saved ZeusDB index from disk.

        A directory saved with a journal beside it is recovered: every
        mutation the journal holds since the directory was last saved is
        replayed, the journal is reopened, and the index keeps recording to
        it. See HNSWIndex.journal_to for what a journal is. A journaled
        directory saved by a release before 0.14.0 is upgraded by its first
        load to format 5.0.0, which those releases do not open, so keep a
        copy from before the upgrade where you may need to go back.

        The load holds the directory's lock, a file beside it named
        <path>.zdblock, while it reads where that file can be locked, and a
        journaled index keeps it until the index is dropped, so a second
        index on the same directory, in this process or another, raises
        RuntimeError (CollectionLocked). A journaled directory on a medium
        that refuses writes, or one this process has no permission to write,
        opens read only with a RuntimeWarning where the load replays its
        journal: every record is replayed in memory, nothing on the medium
        changes, add() names every record in errors, every other change is
        refused with RuntimeError (CollectionReadOnly), and save() into
        another directory copies it somewhere writable. A directory holding a
        feature this build does
        not know, which its manifest marks read_only, opens read only the
        same way whatever the medium, where its journal holds no record of a
        kind this build does not know, and there add() names every record in
        errors, and every other change, every save, checkpoint(), journal_to()
        and backup() is refused with RuntimeError (FeatureReadOnly). A
        journaled directory below format 5.0.0 whose identity records the
        largest generation a manifest can hold opens read only the same way
        where the load replays its journal, since that load's upgrade is a
        save and no save can record the generation after it, and add() names
        every record in errors, and every other
        change, save, checkpoint() and backup() is refused with RuntimeError
        naming that generation. A directory a release before 0.14.0 wrote
        from values past a bound, being a raw vector of an l2, dot or l1
        index whose Euclidean norm passes 2^62, a codebook value past 2^62, a
        scale past the largest one vectors within 2^62 fit, a sparse value
        whose magnitude passes 2^40 or a term weighting k1 past 2^40, opens
        read only the same way, journaled or not and whatever the medium: a
        RuntimeWarning names the value, its file and the bound, add() names
        every record in errors, and every other change, save, checkpoint()
        and backup() is refused with RuntimeError in the same words. An index
        that keeps no raw vector is held to its codebook or its scales alone,
        which bound each value a record decodes to and not the record's norm.
        A codebook or a scale so far past its bound that a centroid's squared
        norm, the squared distance between two centroids or 254 times a scale
        passes what a float32 holds raises RuntimeError naming it, since every
        distance the index takes reads them. A directory an earlier release
        saved under a sparse space name that leads outside it opens and reads,
        and every save, checkpoint(), journal_to() and backup() of
        it is refused with RuntimeError before anything is written, since a
        save would put that space's files outside the directory. Where the
        load itself would write it, to upgrade a journaled directory below
        format 5.0.0 or for a checkpoint a repair or an abort takes, it opens
        read only the same way, and add() names every record in errors.

        Args:
            path: Path to the .zdb directory containing the saved index
            tokenizer: The tokenizer the index's text layer was declared
                with, where the directory cannot rebuild it. A directory
                whose sparse space was declared with tokenizer="simple"
                records that and needs nothing here. One declared with a
                callable of your own records the tokenizer as external and
                cannot reproduce it, so it opens only when a callable is
                handed here, and raises RuntimeError naming the space
                otherwise. A callable handed for a directory that recorded
                "simple", "simple" handed for one that recorded external,
                and anything handed for a directory with no text layer are
                each refused, since opening the index under a tokenizer it
                was not declared with would count a query's terms
                differently from its records'. The tokenizer is stored and
                never run by the load. A journaled directory needs it the
                same way, since the records replayed from the journal are
                queried through it.
            durability: What a call promises about its records from now on,
                for a directory that has a journal: "call" (the default),
                "interval" or "none", exactly as journal_to takes them. It
                is not recorded in the directory, because a bulk loader and
                a long-running process open the same directory wanting
                different ones, so name it on every load that wants other
                than the default. Naming it for a directory with no journal
                raises ValueError rather than being ignored.
            interval_ms: The flush interval under durability="interval",
                10 by default. Refused under any other durability.
            checkpoint_only: Open the directory as it was at its last save
                and leave the journal beside it alone: nothing is replayed,
                the journal is neither read nor opened, and the index
                records nothing until journal_to is called on it. This is
                the way in for a directory copied without its journal, which
                load otherwise refuses with FileNotFoundError naming the
                journal, and for a caller who wants the state as of the
                checkpoint. durability and interval_ms do not apply and are
                refused beside it.
            repair: Load a directory whose journal is damaged, which load
                otherwise refuses naming repair=True. Every whole call
                before the first call the damage touches is replayed, that
                call and everything after it in the journal are copied into
                <path>.zdbjournal/quarantine/ beside a repair.json that
                describes them, the journal is cut there, and the directory
                is saved. A journal of format version 1 marks no calls, so it
                is cut at the damaged record itself, or at its first byte
                where its header does not read. A stale segment whose header
                does not read is copied there whole instead, and nothing is
                cut. A RuntimeWarning names the damage, the records set aside
                and the folder, and index.recovery reports the same. A
                directory with nothing damaged and no repair unfinished loads
                as it would without repair. Where the index opens read only,
                nothing is set aside or changed. Refused beside
                checkpoint_only with ValueError.

        Returns:
            HNSWIndex: The loaded index ready for use. index.recovery says
            what the load did, such as the records it replayed and any
            damage it found.

        A loaded journaled index holds its journal open until the index is
        dropped, and a segment deleted or moved under a live index is one the
        directory can no longer replay, so drop the index before touching the
        journal.

        A directory below format 5.0.0 whose manifest records created_at as
        anything but an RFC 3339 time opens with its saved_at in its place,
        or with the time of the load where that is not one either. A time
        whose offset's minus is U+2212, or whose second is 60 in any minute,
        is read as one as well. A RuntimeWarning names both values,
        index.recovery reports them under "replaced", and the next save
        writes the value taken.

        Example:
            >>> vdb = VectorDatabase()
            >>> loaded_index = vdb.load("my_index.zdb")
            >>> results = loaded_index.search(query_vector, top_k=5)
        """
        from ._engine import _load_index  # Direct function import
        return _load_index(path, tokenizer, durability=durability, interval_ms=interval_ms,
                           checkpoint_only=checkpoint_only, repair=repair)


    def _validate_quantization_config(self, config: Dict[str, Any], dim: int,
                                      expected_size: Any = None) -> Dict[str, Any]:
        """
        Validate and normalize quantization configuration.

        Args:
            config: Raw quantization configuration
            dim: Vector dimension for validation. A dim the engine refuses
                skips every rule that derives from it and leaves the Rust
                layer to report the real validation error.
            expected_size: The declared record count, used only to decide
                whether the fixed memory quantization costs can be repaid.
                None, a non-integer or a value the engine refuses skips that
                check and leaves the Rust layer to report the real validation
                error.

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
            return self._validate_int8_config(validated_config, dim, expected_size)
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

        # Every rule below derives from dim, and the engine refuses a dim it
        # does not take before it reads this config, so for such a dim the
        # rules stand aside and the engine's refusal names dim.
        if not self._engine_takes(dim, self._ENGINE_MAX_DIM):
            return validated_config

        # Validate subvectors
        #
        # An unset subvectors is derived from the dimension rather than fixed at
        # 8. See _default_subvectors for what 8 produced and why the quantity
        # that has to be held steady is the compression ratio.
        subvectors = validated_config.get('subvectors')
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
        bits = validated_config.get('bits')
        if bits is None:
            bits = 8
        if not isinstance(bits, int) or bits < 1 or bits > 8:
            raise ValueError(f"bits must be an integer between 1 and 8, got {_integer_text(bits)}")
        
        validated_config['bits'] = bits
        
        # Calculate smart training size if not provided
        training_size = validated_config.get('training_size')
        if training_size is None:
            training_size = self._calculate_smart_training_size(subvectors, bits)
        else:
            if not isinstance(training_size, int):
                raise ValueError(
                    f"training_size must be an integer, got {training_size!r}, of type "
                    f"{type(training_size).__name__}."
                )
            if training_size < 1000:
                raise ValueError(f"training_size must be at least 1000 for stable k-means clustering, got {_integer_text(training_size)}")
        
        validated_config['training_size'] = training_size
        
        # Validate max training vectors if provided
        max_training_vectors = validated_config.get('max_training_vectors')
        if max_training_vectors is not None:
            if not isinstance(max_training_vectors, int):
                raise ValueError(
                    f"max_training_vectors must be an integer, got {max_training_vectors!r}, "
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

        # Calculate and warn about memory usage. It returns whether this
        # configuration will ever train at its declared size, which the storage
        # mode warning below needs, because a mode warning describing what a
        # trained index holds describes a state an untrained one never reaches.
        never_trains = self._check_memory_usage(validated_config, dim, expected_size,
                                                subvectors_was_derived)

        # Say what the mode is for, and what it costs.
        #
        # Three earlier versions of this warning each got the memory wrong in a
        # different way. It quoted the compression ratio as a memory multiplier,
        # which is a different quantity. Then it said the mode drops nothing.
        # Then it said the mode drops the graph's own copy of every point, and
        # quoted 0.69 times an unquantized index at 10,000 records of dimension
        # 768 and 0.59 times at 100,000.
        #
        # The graph has no copy of its own. A raw vector is held once, in a
        # store the graph is handed, and quantized_with_raw keeps that store and
        # adds the codes and the trained tables to it. Every term is an
        # addition, so the mode holds more than an unquantized index at every
        # record count and there is no break even to name.
        #
        # The figures below are exact from this configuration rather than
        # measured on somebody else's corpus, which is what every superseded
        # version quoted. A ratio needs the graph's neighbour lists in the
        # denominator and those are data dependent; these two terms are not.
        #
        # The warning names the query cost as well as the memory. It named the
        # memory alone, and the memory is the smaller of the two: the mode is
        # the only one that reranks, a rerank fetches candidates in proportion
        # to the record count and rescores every one of them against a raw
        # vector, and the traversal has to be as wide as the fetch. So the
        # search cost grows with the record count where an unquantized search
        # grows with its logarithm, and on a corpus whose codes rank badly the
        # default fetch measured at 11.4 percent of the records. That is not a
        # figure create() can predict, since it is a property of the caller's
        # data, which is why the sentence points at the three keys that report
        # it rather than quoting a number.
        #
        # Suppressed where the configuration never trains, because then no
        # codebook is built, no code is stored and the index holds exactly what
        # an unquantized one holds. _check_memory_usage has already said so, and
        # that is the problem to fix first.
        if storage_mode == 'quantized_with_raw' and not never_trains:
            import warnings
            fixed_mb = (self._fixed_quantization_bytes(dim, subvectors, bits)
                        / (1024 * 1024))
            warnings.warn(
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
                "get_records() returns what you inserted, and it is the only route to "
                "'quantized_only' without re-adding every record. Use 'quantized_only' "
                "where memory is the constraint, and an unquantized index with "
                "ef_search raised where accuracy is. get_stats() reports what your own "
                "index holds, under total_memory_mb.",
                UserWarning,
                stacklevel=3
            )
        
        # Final safety check: ensure all expected keys are present
        # This is a final defensive programming - all the keys should already be set above, but added just in case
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
    # rather than its shape. Fitted on the first 10,000 records of three
    # corpora of 100,000 and applied to all of them, the scales clipped a
    # hundredth of a percent of the values and moved recall at 10 by between
    # 0.0002 and 0.0014 against scales fitted on every record, once upward,
    # so the sample is fit for the purpose at this size and a larger one
    # would buy nothing measurable.
    DEFAULT_INT8_TRAINING_SIZE = 10_000

    def _validate_int8_config(self, config: Dict[str, Any], dim: int,
                              expected_size: Any = None) -> Dict[str, Any]:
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

        Returns:
            Validated and normalized configuration

        Raises:
            ValueError: If configuration is invalid
        """
        import warnings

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

        training_size = config.get('training_size')
        if training_size is None:
            training_size = self.DEFAULT_INT8_TRAINING_SIZE
        elif not isinstance(training_size, int):
            raise ValueError(
                f"training_size must be an integer, got {training_size!r}, of type "
                f"{type(training_size).__name__}."
            )
        elif isinstance(training_size, bool) or training_size < 1000:
            raise ValueError(f"training_size must be at least 1000, got {_integer_text(training_size)}")
        config['training_size'] = training_size

        max_training_vectors = config.get('max_training_vectors')
        if max_training_vectors is not None:
            if not isinstance(max_training_vectors, int):
                raise ValueError(
                    f"max_training_vectors must be an integer, got {max_training_vectors!r}, "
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
                "quantized graph sits between 0.006 and 0.018 of recall at 10 below a raw "
                "graph on the three corpora it was measured on at 100,000 records, so a raw "
                "vector kept beside every row would cost four bytes a value to recover less "
                "than that. Use 'quantized_only', or a raw index with ef_search raised where "
                "the last hundredth of recall matters."
            )
        if storage_mode != 'quantized_only':
            raise ValueError(
                f"Invalid storage_mode: {_setting_text(given_mode)}. Under type 'int8' the one mode is quantized_only"
            )
        config['storage_mode'] = storage_mode

        # An index whose declared size never reaches training_size never fits
        # its scales, holds every record raw exactly as an unquantized index
        # does, and gains nothing; the same warning the product quantized
        # scheme gives, from the same frame.
        # A value the engine refuses declares no size, so the warnings that
        # derive from it stand aside and the engine's refusal names it.
        declared_size = (
            expected_size
            if isinstance(expected_size, int) and not isinstance(expected_size, bool)
            and self._engine_takes(expected_size, self._ENGINE_MAX_EXPECTED_SIZE)
            else None
        )
        if declared_size is not None and declared_size < training_size:
            warnings.warn(
                f"expected_size={expected_size} is below "
                f"training_size={_integer_text(training_size)}, so training will never trigger "
                f"at the declared size and quantization will never engage. Raise "
                f"expected_size if the estimate is low, lower training_size, or "
                f"drop quantization_config.",
                UserWarning,
                stacklevel=3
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
        #
        # 39 points per centroid is the floor below which a codebook is
        # fitted on too little data to be stable. Raising it to 256 was
        # measured rather than assumed, at dim 768 over 100,000 records on an
        # anisotropic embedding-like corpus, 100 queries:
        #
        #   training_size   per centroid   recall@10   build     90th pct depth
        #        1,000            3.9        0.987      64 s          1,722
        #       10,000           39.1        0.989     121 s          1,506
        #       65,536          256.0        0.980     408 s          1,841
        #
        # 6.5 times the training set costs 3.4 times the build and returns
        # slightly less recall, which is inside the 0.013 a codebook draw moves
        # a quantized recall figure by. Training alone costs 3.1 s at 1,000
        # vectors, 40.6 s at 10,000 and 306.2 s at 65,536, being linear in the
        # training set. The default stays where it is because the measurement
        # found nothing to buy.
        centroids_per_subvector = 2 ** bits
        min_samples_per_centroid = 20

        statistical_minimum = centroids_per_subvector * min_samples_per_centroid

        # Practical bounds
        reasonable_minimum = 10000    # Always need at least this for diversity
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
    # with the dimension. The old default of 8 gave 32x at dim 64, 128x at 256,
    # 384x at 768 and 768x at 1,536, so one configuration landed a caller in a
    # different accuracy regime for every embedding model.
    #
    # Recall follows the ratio and not the dimension, which is what makes a
    # fixed width the right shape for the default. Measured on the realistic
    # corpus at 10,000 records, recall at 10 with no rerank reads 0.187, 0.182
    # and 0.184 at 128x for dims 256, 768 and 1,536, and 0.405 and 0.406 at 32x
    # for dims 256 and 768. Two indexes at the same ratio return the same recall
    # at different dimensions and two at the same subvector count do not.
    #
    # A width of 32 is 128x. That is the highest ratio that returns recall at 10
    # above 0.99 at the fetch the default rerank produces, at every corpus size
    # measured. Recall at 10 at the default fetch, dim 768, 200 queries:
    #
    #   ratio   10,000 records   100,000 records
    #   384x    0.9800           0.9935
    #   192x    0.9850           0.9980
    #   128x    0.9925           0.9980
    #    64x    0.9995           1.0000
    #
    # The binding size is the smaller one, which is not where it was expected.
    # At 100,000 records the fetch is 2 percent of the corpus and the deepest
    # true neighbour sits at 1.92 percent, so even 384x clears the bar. At
    # 10,000 records the fetch was the rerank floor of 200 when this was
    # measured, and 384x needs 208.
    #
    # Going further down the ratio costs memory and build time and returns
    # nothing on recall. At 100,000 records of dim 768, 32x holds 111MB more
    # resident memory and builds in 521s against 170 for the same recall, and
    # 16x holds 160MB more and builds in 846s. At 10,000 records 16x holds
    # 93.8MB where an unquantized index holds 89.6, so the memory case is gone
    # by then and a default cannot sit there.
    #
    # Query time is the one axis where a lower ratio can win, and it wins only
    # at the bottom of the range and only at scale. A lower ratio needs a
    # shallower fetch and pays more per candidate. Between 384x and 32x the two
    # cancel and the latency at matched recall is flat. At 16x the fetch
    # collapses, from 1,921 candidates at 128x to 222 at 100,000 records, and
    # the query falls to 4.32ms against 13.08. That is a real trade and it is
    # documented in the README rather than taken by default, because it costs
    # more memory than not quantizing at 10,000 records and five times the build
    # at 100,000.
    DEFAULT_SUBVECTOR_WIDTH = 32

    # Floor on the derived count. A code is one byte per subvector, so a small
    # count is a small code space, and at 2 subvectors of 8 bits there are only
    # 65,536 distinct codes for the whole corpus. Eight is 256^8, which is far
    # beyond any corpus, so the floor costs nothing above it. It binds below dim
    # 256, where it holds the ratio under 128x rather than at it.
    DEFAULT_SUBVECTOR_FLOOR = 8

    # Ceiling on the derived count, because the centroid distance table is
    # subvectors * 2^bits * (2^bits - 1) / 2 * 4 bytes and the graph build does
    # one table lookup per subvector per comparison, so both grow linearly in
    # the subvector count. It binds above dim 6,144.
    DEFAULT_SUBVECTOR_CEILING = 192

    # MEASURED_RECORD_OVERHEAD_BYTES, QUANTIZATION_REPAYS_SAVING_SHARE and
    # _memory_saving_share used to sit here, modelling the share of an
    # unquantized index that quantization removes. All three are gone, and the
    # low dimension warning they drove is gone with them.
    #
    # The model had an unquantized record at two copies of its vector, one in a
    # storage map and one inside the graph, and credited quantized_with_raw
    # with replacing the graph's copy. There is one copy now, held in a store
    # the graph is handed rather than owns, so the first half was wrong by a
    # factor of two and the second half described a saving that does not
    # happen.
    #
    # It was not replaced by a corrected version, because the quantity it
    # returned cannot be computed from the configuration. The share is
    # `dim * 4 - 2 * subvectors` over what a record costs in total, and that
    # total carries the graph's neighbour lists, which are data dependent. On
    # 50,000 records at m 32 the links and the bookkeeping came to 823 bytes a
    # record on sift-128 and 1,152 on dbpedia-openai, a spread of 40 percent
    # between two real corpora at the same record count and the same degree.
    # The old constant of 2,740 was fitted as the residual after subtracting
    # two copies of the vector, so it absorbed that spread into a figure that
    # looked flat.
    #
    # Under any overhead in that range the share crosses one fifth below dim 64
    # for quantized_only, which is under every embedding model in use, and it
    # is negative at every dimension for quantized_with_raw. A gate that cannot
    # fire on real data and a gate that is meaningless are not worth a fitted
    # constant, so what survives is the break even arithmetic in
    # _check_memory_usage. That needs no fitting, because the fixed bytes and
    # the per record saving are both exact from the configuration alone.

    @staticmethod
    def _fixed_quantization_bytes(dim: int, subvectors: int, bits: int) -> int:
        """Bytes a trained quantizer holds whatever the record count.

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
        # the clamp, has nothing to pick from. Fall back to every divisor.
        if not allowed:
            allowed = [d for d in sorted(divisors) if d <= self.DEFAULT_SUBVECTOR_CEILING]

        return min(allowed, key=lambda d: (abs(d - target), -d))
    




    def _check_memory_usage(self, config: Dict[str, Any], dim: int,
                            expected_size: Any = None,
                            subvectors_was_derived: bool = False) -> bool:
        """
        Warn about the fixed memory and the compression the configuration implies.

        Returns whether the declared size is below `training_size`, so that the
        caller can suppress a warning describing a trained index.

        Every figure here is fixed by the configuration and by the declared
        expected_size. Nothing that depends on the record count the index
        actually reaches belongs here, because create() does not know it.
        get_stats() reports the record dependent figures.

        Args:
            config: Validated quantization configuration
            dim: Vector dimension
            expected_size: The declared record count, or None to skip the break
                even check

        Every warning here carries stacklevel=4, because it is raised four
        frames below the caller: this method, `_validate_quantization_config`,
        `create` and then the user. That is what attributes the warning to the
        `create()` the caller wrote rather than to the line inside
        `_validate_quantization_config` that calls this.
        `_warn_if_selection_disabled` carries 3, from one frame higher.
        """
        import warnings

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
        # at the default 8 subvectors of 8 bits, where the full square was
        # 2.00MB. It is built at training and it is usually the larger of the
        # two fixed costs, so a warning that counted only the codebook was
        # looking at the smaller number.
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
            warnings.warn(
                f"expected_size={expected_size} is below "
                f"training_size={_integer_text(training_size)}, so training will never trigger "
                f"at the declared size and quantization will never engage. Raise "
                f"expected_size if the estimate is low, lower training_size, or "
                f"drop quantization_config.",
                UserWarning,
                stacklevel=4
            )

        # Whether the configuration can repay its fixed cost at the size the
        # caller declared.
        #
        # A raw vector is held once, in a store the graph is handed rather than
        # owns. An unquantized record therefore costs dim * 4 bytes of vector,
        # and both quantized modes hold two codes of subvectors bytes each, one
        # in that store and one in the map keyed by external id.
        #
        # Under quantized_only the vector goes. The records collected for
        # training are released the moment their codes are stored, so a trained
        # index holds no vector for any record:
        #
        #   saved(N) = N * (dim * 4 - 2 * subvectors) - fixed_bytes
        #
        # That is the steady state figure rather than a conservative one. The
        # mode pays for two codes a record, so the per record term subtracts
        # `2 * subvectors` rather than `subvectors`.
        #
        # quantized_with_raw keeps the vector and adds the codes to it, so its
        # per record delta is plus 2 * subvectors and its fixed delta is plus
        # the tables. Both terms are positive and no N turns the sum negative,
        # so the mode has no break even and does not reach this arithmetic. The
        # warning that names the mode says so directly instead. It was excluded
        # here until recently on the claim that it drops nothing, then admitted
        # on the claim that it drops the graph's own copy of every point. The
        # graph has no copy of its own to drop.
        break_even = None
        per_record = original_bytes_per_vector - 2 * subvectors
        if storage_mode == 'quantized_only' and per_record > 0:
            break_even = -(-fixed_bytes // per_record)

        cannot_pay = (
            not never_trains
            and break_even is not None
            and declared_size is not None
            and declared_size < break_even
        )

        if cannot_pay:
            warnings.warn(
                f"This quantization configuration will use more memory than an "
                f"unquantized index at expected_size={expected_size}. It holds "
                f"{fixed_memory_mb:.2f}MB of codebook and centroid distance table "
                f"whatever the record count, and starts saving above {break_even} "
                f"records. Raise expected_size if the estimate is low, or drop "
                f"quantization_config.",
                UserWarning,
                stacklevel=4
            )

        # Warn about large fixed memory, but only where the configuration does
        # pay and does train, since the warnings above already cover the other
        # cases. At most one of the three fires.
        #
        # The threshold was 100MB while the table was a full square. Halving the
        # table halved the quantity the threshold measures, so it halves with
        # it, keeping the same configurations in scope. At dim 1536 with 512
        # subvectors of 8 bits the fixed memory is 65.2MB, which fired at 129.5MB
        # against 100 before this change and fires at 65.2MB against 50 after it.
        if fixed_memory_mb > 50 and not cannot_pay and not never_trains:
            warnings.warn(
                f"Large fixed quantization memory: {fixed_memory_mb:.1f}MB, being "
                f"{centroid_memory_mb:.1f}MB of centroids and {sdc_memory_mb:.1f}MB of "
                f"centroid distance table. This is held whatever the record count. "
                f"Reduce bits ({bits}) to lower both, or subvectors ({subvectors}) to "
                f"lower the table.",
                UserWarning,
                stacklevel=4
            )

        # A low dimension warning used to sit here, firing where a model put the
        # saving below a fifth of what an unquantized index holds. The model is
        # gone and this went with it; the note where it stood says why. Both
        # halves of what it was for are still covered. quantized_with_raw is
        # described by the warning that names the mode, and quantized_only is
        # covered by the break even warning above, which is exact rather than
        # modelled.

        # A `compression_ratio < 4` branch used to sit here, advising a larger
        # subvectors count for better compression. It could not fire and the
        # advice was backwards. subvectors is validated at no more than dim, so
        # the ratio is at least dim * 4 / dim, which is exactly 4 and never
        # below it. Raising subvectors lowers the ratio rather than raising it.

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
            warnings.warn(
                f"Very high compression ratio: {compression_ratio:.1f}x may significantly impact recall quality. "
                f"Increase subvectors ({subvectors}) to lower it, at the cost of memory and build time.",
                UserWarning,
                stacklevel=4
            )

        return never_trains

    @classmethod
    def available_index_types(cls) -> list[str]:
        """Return list of all supported index types."""
        return sorted(cls._index_types.keys())
    