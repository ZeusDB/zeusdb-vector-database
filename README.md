<p align="center" width="100%">
  <img src="https://github.com/user-attachments/assets/ad21baec-6f4c-445c-b423-88a081ca2b97" alt="zeusdb-vector-database-logo-cropped" />
  <h1 align="center">ZeusDB Vector Database</h1>
</p>

<!-- <h2 align="center">Fast, Rust-powered vector database for similarity search</h2> -->
<!--**Fast, Rust-powered vector database for similarity search** -->

<!-- badges: start -->

<div align="center">
  <table>
    <tr>
      <td><strong>Meta</strong></td>
      <td>
        <a href="https://pypi.org/project/zeusdb-vector-database/"><img src="https://img.shields.io/pypi/v/zeusdb-vector-database?label=PyPI&color=blue"></a>&nbsp;
        <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%7C3.11%7C3.12%7C3.13%7C3.14%7C3.15-blue?logo=python&logoColor=ffdd54"></a>&nbsp;
        <a href="https://github.com/zeusdb/zeusdb-vector-database/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>&nbsp;
        <a href="https://www.rust-lang.org"><img src="https://img.shields.io/badge/Powered%20by-Rust-black?logo=rust&logoColor=white" alt="Powered by Rust"></a>&nbsp;
        <a href="https://github.com/ZeusDB"><img src="https://github.com/user-attachments/assets/e140d900-1160-4eaa-85c0-2b3507a5f0f5" alt="ZeusDB"></a>&nbsp;
      </td>
    </tr>
  </table>
</div>

<!-- badges: end -->

<br />

## ℹ️ What is ZeusDB Vector Database?

ZeusDB Vector Database is a high-performance, Rust-powered vector database designed for fast similarity search across high-dimensional data. It enables efficient approximate nearest neighbor (ANN) search, ideal for use cases like document retrieval, semantic search, recommendation systems, and AI-powered assistants.

ZeusDB leverages the HNSW (Hierarchical Navigable Small World) algorithm for speed and accuracy, with native Python bindings for easy integration into data science and machine learning workflows. Whether you're indexing millions of vectors or running low-latency queries in production, ZeusDB offers a lightweight, extensible foundation for scalable vector search.

<br/>

## ⭐ Features

🐍 User-friendly Python API for adding vectors and running similarity searches

🔥 High-performance Rust backend optimized for speed and concurrency

🔍 Approximate Nearest Neighbor (ANN) search using HNSW for fast, accurate results

📦 Product Quantization (PQ) for compact storage and faster distance computations

🔢 Scalar quantization (INT8), one signed byte a value, on every distance metric

📥 Flexible input formats, including native Python types and NumPy arrays

🗂️ Metadata-aware filtering for precise and contextual querying

🔤 Text search over a sparse space, with a built-in tokenizer or one you supply

🔀 Hybrid search that runs dense, sparse and text arms over one candidate set and fuses them by rank

💾 Save and load complete indexes to disk

🧾 A journal beside the saved directory, so a process that stops loses nothing a call had returned from

<br/>

## 📦 Installation

You can install ZeusDB Vector Database with 'uv' or alternatively using 'pip'.

### Recommended (with uv):
```bash
uv pip install zeusdb-vector-database
```

### Alternatively (using pip):
```bash
pip install zeusdb-vector-database
```

<br/>

## 🔥 Quick Start Example

```python
# Import the vector database module
from zeusdb_vector_database import VectorDatabase

# Instantiate the VectorDatabase class
vdb = VectorDatabase()

# Initialize and set up the database resources
index = vdb.create(index_type="hnsw", dim=8)

# Vector embeddings with accompanying IDs and Metadata
records = [
    {"id": "doc_001", "values": [0.1, 0.2, 0.3, 0.1, 0.4, 0.2, 0.6, 0.7], "metadata": {"author": "Alice"}},
    {"id": "doc_002", "values": [0.9, 0.1, 0.4, 0.2, 0.8, 0.5, 0.3, 0.9], "metadata": {"author": "Bob"}},
    {"id": "doc_003", "values": [0.11, 0.21, 0.31, 0.15, 0.41, 0.22, 0.61, 0.72], "metadata": {"author": "Alice"}},
    {"id": "doc_004", "values": [0.85, 0.15, 0.42, 0.27, 0.83, 0.52, 0.33, 0.95], "metadata": {"author": "Bob"}},
    {"id": "doc_005", "values": [0.12, 0.22, 0.33, 0.13, 0.45, 0.23, 0.65, 0.71], "metadata": {"author": "Alice"}},
]

# Upload records using the `add()` method
add_result = index.add(records)
print(add_result.summary())

# Perform a similarity search and print the top 2 results
query_vector = [0.1, 0.2, 0.3, 0.1, 0.4, 0.2, 0.6, 0.7]

results = index.search(vector=query_vector, filter=None, top_k=2)

for i, res in enumerate(results, 1):
    print(f"{i}. ID: {res['id']}, Score: {res['score']:.6f}, Metadata: {res['metadata']}")
```

*Results Output:*
```
5 inserted, 0 errors
1. ID: doc_001, Score: 0.000000, Metadata: {'author': 'Alice'}
2. ID: doc_003, Score: 0.000988, Metadata: {'author': 'Alice'}
```

`add_result.summary()` returns a plain ASCII string, so it prints on any console encoding. The same counts are on `add_result.total_inserted` and `add_result.total_errors` if you want the numbers rather than the sentence.

<br/>

## ✅ Supported Distance Metrics

ZeusDB Vector Database supports the following metrics for vector similarity search. All metric names are case-insensitive, so "cosine", "COSINE", and "Cosine" are treated identically.

| Metric | Description                          | Accepted Values (case-insensitive)  | Product quantization | Scalar quantization |
|--------|--------------------------------------|--------|--------|--------|
| cosine | Cosine Distance (1 - Cosine Similarity) | "cosine", "COSINE", "Cosine" | supported | supported |
| l1     | Manhattan distance                   | "l1", "L1" | refused | supported |
| l2     | Euclidean distance                 | "l2", "L2" | supported | supported |
| dot    | Inner product, reported as 1 - dot | "dot", "DOT" | refused | supported |

### 📏 Scores vs Distances

All distance metrics in ZeusDB Vector Database return distance values, not similarity scores:

 - Lower values = more similar
 - A vector identical to the query scores 0.0, or a value within floating point error of it

This applies to all distance types, including cosine. `dot` is the one exception, since its score is `1 - dot`, so a vector identical to the query scores 1 minus its squared length, and an inner product above one scores below zero.

Under `cosine`, vectors are stored normalized to unit length, so a vector you read back is the normalized form. Once a `quantized_only` index is trained, it is an approximation, which can have another length.

<br/>

## ✨ Usage

ZeusDB Vector Database makes it easy to work with high-dimensional vector data using a fast, memory-efficient HNSW index. Whether you're building semantic search, recommendation engines, or embedding-based clustering, the workflow is simple and intuitive.

**Three simple steps**

1. **Create an index** using `.create()`
2. **Add data** using `.add(...)`
3. **Conduct a similarity search** using `.search(...)`

Each step is covered below.

<br/>

### 1️⃣ Create an Index

To get started, first initialize a VectorDatabase and create an HNSWIndex. You can configure the vector dimension, distance metric, and graph construction parameters.

```python
# Import the vector database module
from zeusdb_vector_database import VectorDatabase

# Instantiate the VectorDatabase class
vdb = VectorDatabase()

# Initialize and set up the database resources
index = vdb.create(
    index_type="hnsw",
    dim=8,
    space="cosine",
    m=16,
    ef_construction=200,
    expected_size=5,
)
print(index.info())
```

*Output*
```
HNSWIndex(dim=8, space=cosine, m=16, ef_construction=200, expected_size=5, vectors=0, quantization=none)
```

<br/>

#### 📘 Parameters - `create()`

| Parameter        | Type   | Default   | Description                                                                 |
|------------------|--------|-----------|-----------------------------------------------------------------------------|
| `index_type`     | `str`  | `"hnsw"`  | The type of vector index to create. Currently only `"hnsw"` is supported. Case-insensitive. |
| `dim`            | `int`  | *required* | Dimensionality of the vectors to be indexed, from 1 to 65,536. Each vector must have this length. Required. |
| `space`          | `str`  | `"cosine"`| Distance metric used for similarity search. One of `"cosine"`, `"l1"`, `"l2"`, `"dot"`. Case-insensitive. `"l1"` and `"dot"` cannot be combined with a `quantization_config` of type `"pq"`; type `"int8"` takes all four. |
| `m`              | `int`  | `16` or `32`, see below | The most links a node keeps per layer, twice that at layer zero, from 2 to 256. Higher `m` improves recall but increases index size and build time. |
| `ef_construction`| `int`  | `200`     | Width of the candidate search each insertion runs, from 1 to 4,096. It costs build time and buys graph quality. See below. |
| `expected_size`  | `int`  | `10000`   | Estimated number of records to be inserted, from 1 to 100,000,000. Used for preallocating internal data structures and for choosing the default `m`. Not a hard limit, see below. |
| `quantization_config` | `dict` | `None` | Product or scalar quantization, chosen by its `type`. See [Product Quantization](#️-product-quantization) and [Scalar Quantization](#-scalar-quantization). |
| `indexed_fields` | `list[str]` | `None` | Metadata fields to build a column for, so that a filter naming only those fields does not read every record. Up to 32 names, no duplicates, none of `$and`, `$or` or `$not`. |
| `sparse`         | `dict` | `None` | Declares a sparse space beside the dense one. `tokenizer` makes it a text layer and defaults the weighting to `"bm25"`; without one the weighting defaults to `"dot"`. `name` is the directory the space saves under and defaults to `sparse`. Also takes `unlink` and `lazy_threshold_percent`. See [Text Search](#-text-search) and [Sparse Vectors](#-sparse-vectors). |

**The default `m` depends on `expected_size`.** It is 16 for an `expected_size` of 25,000 or less, and 32 above that. Passing `m` explicitly always wins, and `rebuild()` changes it afterwards.

**`expected_size` is a hint and not a limit.** An index accepts more records than it declared and the graph grows to fit them. An index that passes twice the declared size logs a warning.

**Keep `ef_construction` above `2 × m`.** `create()` warns when the pair reaches that point. The defaults are clear of it.

<br/>

### 2️⃣ Add Data to the Index

ZeusDB provides a flexible `.add(...)` method that supports multiple input formats for inserting or updating vectors in the index. Whether you're adding a single record, a list of documents, or structured arrays, the API is designed to be both intuitive and robust. Each record can include optional metadata for filtering or downstream use.

All formats return an `AddResult` containing `total_inserted`, `total_errors`, `errors`, `vector_shape` and `ids`.

#### ✅ Format 1 – Single Object

```python
index = vdb.create("hnsw", dim=2)

add_result = index.add({
    "id": "doc1",
    "values": [0.1, 0.2],
    "metadata": {"text": "hello"}
})

print(add_result.total_inserted, add_result.total_errors)
print(add_result.is_success())
```

*Output*
```
1 0
True
```

#### ✅ Format 2 – List of Objects

```python
index = vdb.create("hnsw", dim=2)

add_result = index.add([
    {"id": "doc1", "values": [0.1, 0.2], "metadata": {"text": "hello"}},
    {"id": "doc2", "values": [0.3, 0.4], "metadata": {"text": "world"}},
])

print(add_result.total_inserted, add_result.total_errors)
print(add_result.vector_shape)
print(add_result.errors)
```

*Output*
```
2 0
(2, 2)
[]
```

#### ✅ Format 3 – Separate Arrays

```python
index = vdb.create("hnsw", dim=2)

add_result = index.add({
    "ids": ["doc1", "doc2"],
    "embeddings": [[0.1, 0.2], [0.3, 0.4]],
    "metadatas": [{"text": "hello"}, {"text": "world"}],
})
print(add_result)
```

*Output*
```
AddResult(inserted=2, errors=0, shape=(2, 2))
```

`add_result.vector_shape` is the plain tuple `(2, 2)`.

#### ✅ Format 4 – Using NumPy Arrays

ZeusDB also supports NumPy arrays as input for seamless integration with scientific and ML workflows.

```python
import numpy as np

index = vdb.create("hnsw", dim=4)

data = [
    {"id": "doc2", "values": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), "metadata": {"type": "blog"}},
    {"id": "doc3", "values": np.array([0.5, 0.6, 0.7, 0.8], dtype=np.float32), "metadata": {"type": "news"}},
]

result = index.add(data)

print(result.total_inserted, result.total_errors)
```

*Output*
```
2 0
```

#### ✅ Format 5 – Separate Arrays with NumPy

```python
index = vdb.create("hnsw", dim=2)

add_result = index.add({
    "ids": ["doc1", "doc2"],
    "embeddings": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
    "metadatas": [{"text": "hello"}, {"text": "world"}],
})
print(add_result)
```

*Output*
```
AddResult(inserted=2, errors=0, shape=(2, 2))
```

#### ✅ Format 6 – Sparse and text beside the vector

An index declaring a sparse space takes one more key per record. A record dict spells it `text` or `sparse`, a batch dict spells the same thing `texts` or `sparse`, one entry per record.

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=2, sparse={"tokenizer": "simple"})

# A record dict carries text, one key per record.
print(index.add({"id": "doc1", "values": [0.1, 0.2], "text": "the quick brown fox"}))

# A batch dict carries texts, one per record, aligned with ids.
print(index.add({
    "ids": ["doc2", "doc3"],
    "embeddings": [[0.3, 0.4], [0.5, 0.6]],
    "texts": ["a lazy brown dog", "the rain in spain"],
}))

# A record the space takes nothing from leaves the key out.
print(index.add({"id": "doc4", "values": [0.7, 0.8]}))
print(index.get_stats()["sparse_records"], len(index))
```

*Output*
```
AddResult(inserted=1, errors=0, shape=(1, 2))
AddResult(inserted=2, errors=0, shape=(2, 2))
AddResult(inserted=1, errors=0, shape=(1, 2))
3 4
```

| Shape | Text layer | Term ids |
|-------|-----------|----------|
| A record dict, formats 1 and 2 | `text` | `sparse` |
| A batch dict, formats 3 and 5 | `texts` | `sparse` |

<br/>

#### 📘 Parameters - `add()`

| Parameter | Type                                | Default | Description |
|-----------|-------------------------------------|---------|-------------|
| `data`    | `dict`, `list[dict]`, `dict` of arrays, or `np.ndarray` | *required* | Input records to upsert into the index. Supports the six formats above. |
| `overwrite` | `bool`                            | `True`  | Whether an ID already in the index is replaced. With `False`, a colliding record is skipped and counted as an error. |

Re-adding an existing ID replaces the whole record, metadata included.

<br/>

### 3️⃣ Conduct a Similarity Search

Query the index using a new vector and retrieve the top-k nearest neighbors. You can also filter by metadata or return the stored vectors.

The examples below all run against this index:

```python
index = vdb.create(index_type="hnsw", dim=8)
index.add([
    {"id": "doc_001", "values": [0.1, 0.2, 0.3, 0.1, 0.4, 0.2, 0.6, 0.7], "metadata": {"author": "Alice"}},
    {"id": "doc_002", "values": [0.9, 0.1, 0.4, 0.2, 0.8, 0.5, 0.3, 0.9], "metadata": {"author": "Bob"}},
    {"id": "doc_003", "values": [0.11, 0.21, 0.31, 0.15, 0.41, 0.22, 0.61, 0.72], "metadata": {"author": "Alice"}},
    {"id": "doc_004", "values": [0.85, 0.15, 0.42, 0.27, 0.83, 0.52, 0.33, 0.95], "metadata": {"author": "Bob"}},
    {"id": "doc_005", "values": [0.12, 0.22, 0.33, 0.13, 0.45, 0.23, 0.65, 0.71], "metadata": {"author": "Alice"}},
])
query_vector = [0.1, 0.2, 0.3, 0.1, 0.4, 0.2, 0.6, 0.7]
```

#### 🔍 Search Example 1 - Basic (Returning Top 2 most similar)

```python
results = index.search(vector=query_vector, top_k=2)
for res in results:
    print(res["id"], round(res["score"], 6), res["metadata"])
```

*Output*
```
doc_001 0.0 {'author': 'Alice'}
doc_003 0.000988 {'author': 'Alice'}
```

#### 🔍 Search Example 2 - Query with metadata filter

```python
results = index.search(vector=query_vector, filter={"author": "Alice"}, top_k=5)
for res in results:
    print(res["id"], round(res["score"], 6), res["metadata"])
```

*Output*
```
doc_001 0.0 {'author': 'Alice'}
doc_003 0.000988 {'author': 'Alice'}
doc_005 0.001143 {'author': 'Alice'}
```

**The filter decides which records are ranked, not which results survive.** A search asking for five results with a filter matching a hundred records returns the five nearest of those hundred. `top_k` is the page size and nothing else, so there is no need to raise it when you filter. See [Metadata Filtering](#️-metadata-filtering).

#### 🔍 Search Example 3 - Search results include vectors

Set `return_vector=True` to get the stored embedding alongside the metadata and score. Under `cosine` this is the normalized vector, not the values you supplied. Once a `quantized_only` index is trained, it is an approximation, which can have another length.

The vector is a `list` of Python floats, from both `search` and `get_records`.

```python
results = index.search(vector=query_vector, top_k=1, return_vector=True)
print(results[0]["id"], round(results[0]["score"], 6))
print([round(v, 4) for v in results[0]["vector"]])
```

*Output*
```
doc_001 0.0
[0.0913, 0.1826, 0.2739, 0.0913, 0.3651, 0.1826, 0.5477, 0.639]
```

#### 🔍 Search Example 4 - Batch Search with a list of vectors

Perform a similarity search on multiple query vectors at once. The result is a list of result lists, one per query, in the order the queries were given.

```python
batch = [
    [0.1, 0.2, 0.3, 0.1, 0.4, 0.2, 0.6, 0.7],
    [0.9, 0.1, 0.4, 0.2, 0.8, 0.5, 0.3, 0.9],
]
results = index.search(vector=batch, top_k=2)
for q, hits in enumerate(results):
    print(f"query {q}:", [(h["id"], round(h["score"], 6)) for h in hits])
```

*Output*
```
query 0: [('doc_001', 0.0), ('doc_003', 0.000988)]
query 1: [('doc_002', 0.0), ('doc_004', 0.002238)]
```

#### 🔍 Search Example 5 - Batch Search with NumPy Array

```python
query_batch = np.array(batch, dtype=np.float32)

results = index.search(vector=query_batch, top_k=2)
for q, hits in enumerate(results):
    print(f"query {q}:", [h["id"] for h in hits])
```

*Output*
```
query 0: ['doc_001', 'doc_003']
query 1: ['doc_002', 'doc_004']
```

#### 🔍 Search Example 6 - Batch Search with metadata filter

The same filter is applied to every query in the batch. Each query gets the two nearest of Alice's documents, which for the second query are not among its two nearest documents overall.

```python
results = index.search(batch, filter={"author": "Alice"}, top_k=2)
for q, hits in enumerate(results):
    print(f"query {q}:", [h["id"] for h in hits])
```

*Output*
```
query 0: ['doc_001', 'doc_003']
query 1: ['doc_005', 'doc_003']
```

<br/>

#### 📘 Parameters - `search()`

The `search()` method retrieves the top-k most similar vectors from the index given an input query vector. Results include the vector ID, distance score, metadata, and optionally the stored vector.

| Parameter         | Type                            | Default   | Description                                                                 |
|------------------|----------------------------------|-----------|-----------------------------------------------------------------------------|
| `vector`         | `List[float]`, `List[List[float]]`, or `np.ndarray`  | *required* | The query vector (single: `List[float]` or 1D `np.ndarray`) or batch of query vectors (`List[List[float]]` or 2D `np.ndarray`). Must match the index dimension and contain only finite values within the float32 range. An array must be of an integer or floating dtype. |
| `filter`         | `Dict[str, Any] \| None`         | `None`    | Optional metadata filter. Values may be a plain value for equality or a dict of operators, and `$and`, `$or` and `$not` compose them. See [Filter Operators](#-filter-operators-reference) and [Boolean composition](#-boolean-composition). |
| `top_k`          | `int`                            | `10`      | Number of nearest neighbors to return, from 0 to 65,536. |
| `ef_search`      | `int \| None`                    | see below | Search complexity parameter, from 0 to 131,072. Higher values improve accuracy at the cost of speed. |
| `return_vector`  | `bool`                           | `False`   | If `True`, each result includes the stored embedding vector under a `vector` key. |
| `rerank`         | `int \| None`                    | derived from the record count | Candidates fetched per requested result before rescoring against raw vectors. Only applies to a quantized index whose `storage_mode` is `quantized_with_raw`. |

**The default `ef_search` depends on the distance metric.** It is `max(2 × top_k, 100)` for `cosine` and `dot`, and `max(2 × top_k, 150)` for `l1` and `l2`.

A query vector containing `NaN` or an infinity raises `ValueError` rather than returning meaningless distances.

`search()` asks one space. To ask several in one call, see [Hybrid Search](#-hybrid-search).

<br/>

### 🧰 Additional functionality

ZeusDB Vector Database includes a suite of utility functions to help you inspect, manage, and maintain your index. You can view index configuration, attach custom metadata, list stored records, and remove vectors by ID.

#### ☑️ Check the details of your HNSW index

```python
print(index.info())
```
*Output*
```
HNSWIndex(dim=8, space=cosine, m=16, ef_construction=200, expected_size=10000, vectors=5, quantization=none)
```

<br/>

#### ☑️ Add index level metadata

Index level metadata is a flat `str` to `str` map, separate from the per-record metadata used for filtering. It is preserved by `save()` and `load()`.

```python
index.add_metadata({
    "creator": "John Smith",
    "version": "0.1",
    "created_at": "2024-01-28T11:35:55Z",
    "embedding_model": "example-embedding-model",
    "environment": "production",
})

# View index level metadata by key
print(index.get_metadata("creator"))

# View all index level metadata
for key, value in sorted(index.get_all_metadata().items()):
    print(f"{key}: {value}")
```
*Output*
```
John Smith
created_at: 2024-01-28T11:35:55Z
creator: John Smith
embedding_model: example-embedding-model
environment: production
version: 0.1
```

`get_all_metadata()` returns a `dict` whose keys are in code point order.

<br/>

#### ☑️ List records in the index

```python
for record_id, metadata in index.list(number=5):
    print(record_id, metadata)
```
*Output*
```
doc_001 {'author': 'Alice'}
doc_002 {'author': 'Bob'}
doc_003 {'author': 'Alice'}
doc_004 {'author': 'Bob'}
doc_005 {'author': 'Alice'}
```

`list()` returns `(id, metadata)` tuples **in the order the records were added**, and `offset` pages through them. A record that `add()` replaces moves to the end. It lists every record, in every storage mode, and the order survives `save()` and `load()`.

```python
print(index.list(number=2, offset=0))
print(index.list(number=2, offset=2))
print(index.list(number=2, offset=4))
print(index.list(number=2, offset=99))
```
*Output*
```
[('doc_001', {'author': 'Alice'}), ('doc_002', {'author': 'Bob'})]
[('doc_003', {'author': 'Alice'}), ('doc_004', {'author': 'Bob'})]
[('doc_005', {'author': 'Alice'})]
[]
```

<br/>

#### ☑️ Inspect index statistics

```python
stats = index.get_stats()
for key in ["total_vectors", "graph_nodes", "stranded_graph_nodes", "storage_mode_description"]:
    print(f"{key}: {stats[key]}")
```
*Output*
```
total_vectors: 5
graph_nodes: 5
stranded_graph_nodes: 0
storage_mode_description: raw_only
```

`get_stats()` returns a `str` to `str` map. Every key it carries:

| Key | Holds |
| --- | --- |
| `dimension`, `space`, `m`, `ef_construction`, `expected_size`, `index_type` | The configuration the index was created with |
| `total_vectors` | The live record count |
| `graph_nodes`, `stranded_graph_nodes` | Nodes in the HNSW graph, and how many of them no record uses |
| `raw_vectors_stored`, `quantized_codes_stored` | Records held at full width, and records held as codes or as scalar rows |
| `storage_mode`, `storage_mode_description`, `storage_strategy` | What the index is storing and serving. `storage_strategy` on quantized indexes only |
| `thread_safety` | The locking the index uses |
| `graph_memory_mb` | The HNSW graph, being the neighbour lists and, on a quantized index, the codes or rows it scores against. It holds no raw vector |
| `raw_vectors_memory_mb` | The store holding the raw vectors, at the capacity it asked for. The vectors themselves are `raw_vectors_stored × dimension × 4` bytes |
| `quantized_codes_memory_mb` | The map holding a second copy of every product quantized code, which grows with the record count. `0.00` on a scalar index, whose rows live in the graph alone. Quantized indexes only |
| `codebook_memory_mb`, `sdc_table_memory_mb`, `centroid_norm_memory_mb` | The trained product quantization tables, fixed by `dim`, `subvectors` and `bits`. Product quantized indexes only |
| `scale_memory_mb` | The scales of a scalar index, `dim` floats once per index. Scalar indexes only |
| `index_bookkeeping_memory_mb` | The id store that finds a record, the per-record metadata, the declared columns, the live sets, the table that finds each record's graph node, the index level metadata and, on a product quantized index, the table of the code map |
| `reserved_memory_mb` | The part of `total_memory_mb` no record has been written into. It is committed and not resident, and it is exactly what `shrink_to_fit()` returns |
| `total_memory_mb` | The sum of the memory figures above, `reserved_memory_mb` being inside that sum rather than beside it, plus `sparse_memory_mb` and `dictionary_memory_mb` where the index declares a sparse space |
| `quantization_type` | `pq`, `int8`, or `none` on an unquantized index |
| `raw_vectors_retained` | The storage mode's policy, `none_once_trained` or `all_records`. Quantized indexes only |

On a quantized index it also carries `quantization_active`, `quantization_trained`, `quantization_training_size`, `training_progress`, `training_threshold_reached` and `training_vectors_needed`, and `quantization_compression_ratio` once it is trained. A product quantized index adds the `rerank_` keys. A scalar index adds `quantization_scale` and `quantization_saturated_values`, which [Scalar Quantization](#-scalar-quantization) describes, and carries no `rerank_` key. A journaled index adds `journal_durability`, `journal_records`, `journal_sequence`, `journal_bytes` and `journal_segments`, and `journal_interval_ms` under the `interval` policy. An index with a sparse space adds the keys under [Statistics](#-statistics).

<br/>

#### ☑️ Remove Records

Remove a vector and its metadata with `.remove_point(id)`. This performs a <u>logical deletion</u>:
- The vector stays in the index until `compact()` rebuilds the graph.
- The metadata is removed.
- The vector ID is no longer returned by `.contains()`, `.get_records()`, or `.search()`.

```python
index.remove_point("doc_001")
print("doc_001 present:", index.contains("doc_001"))
print("records remaining:", index.get_vector_count())
```
*Output*
```
doc_001 present: False
records remaining: 4
```

**⚠️ Please Note:** Due to the nature of HNSW, the underlying graph node remains in memory after a point is removed. Searches never return it, but it still occupies memory and edge slots. `compact()` reclaims those nodes.

<br/>

#### ♻️ Reclaim space left by removals and overwrites

Both `remove_point()` and an overwriting `add()` leave a node behind in the graph. `compact()` rebuilds the graph in memory and returns the number of nodes it reclaimed. IDs, metadata, stored vectors, quantized codes and PQ training state all survive.

```python
print("stranded graph nodes:", index.get_stats()["stranded_graph_nodes"])
print("reclaimed:", index.compact())
print("stranded graph nodes:", index.get_stats()["stranded_graph_nodes"])
```
*Output*
```
stranded graph nodes: 1
reclaimed: 1
stranded graph nodes: 0
```

`compact()` costs a full rebuild, proportional to the number of live records rather than to the amount of debris, and it holds both graphs in memory while it runs. It returns 0 and does nothing when there is nothing to reclaim. It is never automatic, so schedule it when your workload has accumulated deletions.

<br/>

#### ☑️ Retrieve records by ID

Use `get_records()` to fetch one or more records by ID, with optional vector inclusion. It returns a list of dicts with `id`, `metadata`, and, when `return_vector` is true, `vector`.

```python
# Single record
print(index.get_records("doc_002", return_vector=False))

# Multiple records
print(index.get_records(["doc_002", "doc_003"], return_vector=False))

# Missing IDs are silently skipped
print(index.get_records(["doc_002", "missing_id"], return_vector=False))

# Vectors are included by default
record = index.get_records("doc_002")[0]
print(sorted(record.keys()), len(record["vector"]))
```

*Output*
```
[{'id': 'doc_002', 'metadata': {'author': 'Bob'}}]
[{'id': 'doc_002', 'metadata': {'author': 'Bob'}}, {'id': 'doc_003', 'metadata': {'author': 'Alice'}}]
[{'id': 'doc_002', 'metadata': {'author': 'Bob'}}]
['id', 'metadata', 'vector'] 8
```

⚠️ `get_records()` only returns results for IDs that exist in the index. Missing IDs are skipped by default, so a shorter list than you asked for is how a missing ID is reported, and the result does not say which one.

`strict=True` raises `KeyError` instead, counting the IDs the index does not hold and naming up to ten of them.

```python
try:
    index.get_records(["doc_002", "missing_id"], strict=True)
except KeyError as error:
    print(error)
```

*Output*
```
'get_records(strict=True) was asked for 1 id the index does not hold: missing_id. Call it without strict=True to receive the records that are present, or test an id with contains(id) first.'
```

**Under `cosine` the vector returned is the normalized one**, not the values you supplied, because that is what the index stores. Under `l1`, `l2` and `dot` it is what you supplied. There is no flag for this and no way to recover the original: the index keeps one copy of each vector and under `cosine` that copy is the unit vector. Keep your own copy if you need the values back.

**Under `quantized_only` the vector returned is a reconstruction from the record's code**, under the same `vector` key and with no marker saying so. `get_stats()["raw_vectors_stored"]` is zero on such an index, which is how to tell. `quantized_with_raw` returns the stored vector exactly.

<br/>

#### ☑️ Change a record's metadata

`update_metadata(id, metadata)` replaces one record's metadata without resupplying its vector. The record keeps its vector, its quantized codes and its graph node, and no node is stranded.

```python
print(index.get_records("doc_002", return_vector=False)[0]["metadata"])
print(index.update_metadata("doc_002", {"author": "Bob", "status": "reviewed"}))
print(sorted(index.get_records("doc_002", return_vector=False)[0]["metadata"].items()))
print(index.update_metadata("no_such_id", {"author": "Nobody"}))
print(index.get_stats()["stranded_graph_nodes"])
```
*Output*
```
{'author': 'Bob'}
True
[('author', 'Bob'), ('status', 'reviewed')]
False
0
```

A record's metadata comes back as a `dict` whose keys are in code point order. Read metadata by key rather than by position.

**The replacement is wholesale, not a merge.** Any key you leave out is gone, which is what `add(overwrite=True)` already does. It returns `False` for an ID the index does not hold, and writes nothing in that case.

Use this rather than reading a record back with `get_records()` and adding it again, which strands one graph node per update.

<br/>

## 🗜️ Product Quantization

Product Quantization (PQ) is a vector compression technique that reduces memory usage by dividing each vector into subvectors and quantizing them independently. A record's compressed form is one byte per subvector, whatever the dimension, so an index over 1536-dimensional vectors with 8 subvectors stores 8 bytes per code in place of 6144 bytes of float32. It is one of two schemes. [Scalar Quantization](#-scalar-quantization) holds one signed byte a value instead, on every metric, and this section is the product quantized one.

ZeusDB Vector Database's PQ implementation features:

✅ Automatic training, triggered on the `add()` call that reaches the configured threshold

✅ Compact codes, one byte per subvector per record

✅ Asymmetric Distance Computation (ADC) for fast search against the codes

✅ Automatic switch from raw to quantized storage once training completes

Product quantization trades recall for memory.

<br />

### 📘 Quantization Configuration Parameters

To enable PQ, pass a `quantization_config` dictionary to the `.create()` index method:

| Parameter | Type | Description | Valid Range | Default |
|-----------|------|-------------|-------------|---------|
| `type` | `str` | Quantization algorithm type. `"int8"` selects [Scalar Quantization](#-scalar-quantization) instead | `"pq"` | *required* |
| `subvectors` | `int` | Number of vector subspaces. Must divide `dim` evenly | 1 to `dim` | derived from `dim`, see below |
| `bits` | `int` | Bits per quantized code, which sets the centroids per subvector to 2^bits | 1 to 8 | `8` |
| `training_size` | `int` | Records collected before training is triggered | ≥ 1000 | `10000` |
| `max_training_vectors` | `int \| None` | Training uses `training_size` records, whatever this is set to | ≥ `training_size` | `None` |
| `storage_mode` | `str` | `"quantized_only"` or `"quantized_with_raw"` | see below | `"quantized_only"` |

**Compression ratio is `dim × 4 / subvectors`.** More subvectors means a longer code, so it lowers the compression ratio and raises accuracy. Fewer subvectors means the opposite. At `dim=1536`, 8 subvectors gives 768x and 16 subvectors gives 384x.

**`subvectors` defaults to the divisor of `dim` from 8 to 192 that is closest to `dim / 32`, rounded to a whole number.** A `dim` with no divisor in that range takes its largest divisor below 8.

| `dim` | default `subvectors` | compression |
|-------|----------------------|-------------|
| 64 | 8 | 32x |
| 128 | 8 | 64x |
| 256 | 8 | 128x |
| 768 | 24 | 128x |
| 1536 | 48 | 128x |
| 3072 | 96 | 128x |

Below `dim=256` the default is the smallest divisor of `dim` from 8 to 192, such as 8 at `dim=128` and 10 at `dim=100`. Pass `subvectors` explicitly for a cheaper, less accurate setting.

`bits` does not change the size of a record's code, which is always one byte per subvector, so lowering it saves no memory per record. It sets the number of centroids per subvector to 2^bits, which sizes the codebook and the centroid distance table. Lowering it costs recall and shortens the build. Leave it at 8 unless the fixed cost or the build time is the constraint.

`create()` emits a `UserWarning` when the configuration looks unbalanced, for example when the compression ratio exceeds 50x, and another when `storage_mode` is `quantized_with_raw`. On a `subvectors` the library derived, the ratio warning fires only where the ratio passes 128x.

It also warns when `quantized_only` cannot repay its fixed memory at the `expected_size` you declared, and names a record count from which it holds less memory than an unquantized index, where there is one. Raise `expected_size` if your estimate was low, or drop `quantization_config`. `quantized_with_raw` has no such record count, because it holds more than an unquantized index at every one, and the warning that names the mode says so. A separate warning fires when `expected_size` is below `training_size`, because an index that never reaches its training threshold never trains.

<br/>

### 🔧 Usage Example 1

```python
from zeusdb_vector_database import VectorDatabase
import numpy as np

vdb = VectorDatabase()

quantization_config = {
    "type": "pq",                        # `pq` for Product Quantization, `int8` for scalar
    "subvectors": 8,                     # 8 subvectors of 192 dims each
    "bits": 8,                           # 256 centroids per subvector (2^8)
    "training_size": 1000,               # Train once 1,000 records are collected
    "storage_mode": "quantized_with_raw" # Keep raw vectors so results can be reranked
}

index = vdb.create(
    index_type="hnsw",
    dim=1536,
    expected_size=2500,
    quantization_config=quantization_config
)

# Add vectors. Training triggers automatically at the threshold.
rng = np.random.default_rng(0)
documents = {
    "ids": [f"doc_{i}" for i in range(2500)],
    "embeddings": rng.random((2500, 1536), dtype=np.float32),
    "metadatas": [{"category": "tech", "year": 2026} for _ in range(2500)],
}

result = index.add(documents)
print("inserted:", result.total_inserted)

# Check quantization status
print("training progress:", f"{index.get_training_progress():.1f}%")
print("storage mode:", index.get_storage_mode())
print("is quantized:", index.is_quantized())

# Get compression statistics
quant_info = index.get_quantization_info()
print("compression ratio:", f"{quant_info['compression_ratio']:.1f}x")
print("codebook memory:", f"{quant_info['memory_mb']:.1f} MB")

# Search works the same way on a quantized index
query_vector = rng.random(1536, dtype=np.float32)
results = index.search(vector=query_vector, top_k=3)
print("results:", len(results), "| keys:", sorted(results[0].keys()))
```

*Output*
```
inserted: 2500
training progress: 100.0%
storage mode: quantized_active
is quantized: True
compression ratio: 768.0x
codebook memory: 1.5 MB
results: 3 | keys: ['id', 'metadata', 'score']
```

The result IDs and scores depend on the data, so they are not shown. Production indexes use a much larger `training_size`; 1,000 is the minimum the validator accepts and keeps this example quick.

`index.info()` reports the quantization state as well:

```python
print(index.info())
```

*Output*
```
HNSWIndex(dim=1536, space=cosine, m=16, ef_construction=200, expected_size=2500, vectors=2500, quantization=pq(subvectors=8, bits=8, trained, active, compression=768.0x))
```

<br />

### 🔧 Usage Example 2 - with explicit storage mode

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()

quantization_config = {
    "type": "pq",
    "subvectors": 8,
    "bits": 8,
    "training_size": 10000,
    "max_training_vectors": 50000,
    "storage_mode": "quantized_only"    # Drop raw vectors once training completes
}

index = vdb.create(
    index_type="hnsw",
    dim=3072,
    expected_size=100000,
    quantization_config=quantization_config
)
```

<br/>

### 📦 Storage modes

| Mode | What it stores | Rerank available | Memory |
|------|----------------|------------------|--------|
| `quantized_only` | Codes for every record; the raw vectors collected for training are released when training completes | No | Below an unquantized index from the record count that `create()`'s warning names, where it names one |
| `quantized_with_raw` | Codes and raw vectors for every record | Yes | Above an unquantized index at every record count. It adds the codes and the trained tables to everything an unquantized index holds |

A scalar index takes `quantized_only` alone and never reranks; [Scalar Quantization](#-scalar-quantization) says why.

Two consequences of `quantized_only` are worth knowing before you pick it.

**The training records are held at full width only until training completes.** Records collected before the threshold is reached are stored raw so the quantizer has something to train on. The moment training completes they are encoded and their raw copies are released, so a trained index in this mode holds no raw vector for any record.

**Once training completes every record exists only as a code, so the vector you read back is an approximation.**

<br/>

## 🔢 Scalar Quantization

Scalar quantization holds every value of a vector as one signed byte. One scale per dimension is fitted when training triggers, and the graph decodes each byte through its scale inside every distance it evaluates. A record costs `dim` bytes, plus four under `cosine`, against `dim × 4` raw.

It takes all four metrics, because the kernel applies the metric's own arithmetic to the decoded values and no table fitted to one objective sits between them. `quantized_only` is the one storage mode it takes.

### 📘 Configuration

| Parameter | Type | Description | Valid Range | Default |
|-----------|------|-------------|-------------|---------|
| `type` | `str` | Quantization algorithm type | `"int8"` | *required* |
| `scale` | `str` | How the scales are fitted, one per dimension | `"per_dimension"` | `"per_dimension"` |
| `training_size` | `int` | Records collected before the scales are fitted | ≥ 1000 | `10000` |
| `max_training_vectors` | `int \| None` | Fitting uses `training_size` records, whatever this is set to | ≥ `training_size` | `None` |
| `storage_mode` | `str` | The one mode a scalar index takes | `"quantized_only"` | `"quantized_only"` |

`subvectors` and `bits` belong to `"pq"` and are refused under `"int8"`, as `scale` is refused under `"pq"`. `storage_mode="quantized_with_raw"` is refused, because the mode exists to rerank against raw vectors and a scalar index gives up too little for that to be worth four bytes a value.

### 🔧 Usage Example

```python
from zeusdb_vector_database import VectorDatabase
import numpy as np

vdb = VectorDatabase()
index = vdb.create(
    index_type="hnsw",
    dim=1536,
    space="cosine",
    expected_size=2500,
    quantization_config={"type": "int8", "training_size": 1000},
)

rng = np.random.default_rng(0)
index.add({
    "ids": [f"doc_{i}" for i in range(2500)],
    "embeddings": rng.random((2500, 1536), dtype=np.float32),
})
print(index.info())

stats = index.get_stats()
for key in ("storage_mode_description", "raw_vectors_stored", "quantized_codes_stored",
            "quantization_type", "quantization_scale", "quantization_saturated_values"):
    print(f"{key}: {stats[key]}")
```

*Output*

```
HNSWIndex(dim=1536, space=cosine, m=16, ef_construction=200, expected_size=2500, vectors=2500, quantization=int8(scale=per_dimension, trained, active, compression=4.0x))
storage_mode_description: quantized_active
raw_vectors_stored: 0
quantized_codes_stored: 2500
quantization_type: int8
quantization_scale: per_dimension
quantization_saturated_values: 1458
```

### 📊 What it costs and saves

A scalar index holds `dim` bytes a record in place of `dim × 4`. A trained index writes `int8_scales.zdbint8` in place of `pq_centroids.bin`.

**A value beyond the range its dimension's sample reached is clipped, not refused.** `quantization_saturated_values` counts every clipped value, and a rate that climbs as records arrive says the sample no longer covers the data.

<br/>

## 💾 Persistence

ZeusDB Vector Database can save and restore complete indexes on disk, which lets you preserve your work, move indexes between systems, and back up production deployments.

The persistence system supports:

✅ **Complete state preservation** for vectors, per-record metadata, index level metadata, ID mappings and quantization models

✅ **Hybrid storage format**, binary encoding for vectors with human-readable JSON for metadata

✅ **Quantization support**, both raw and quantized storage modes, including the trained codebook or scales

✅ **Training state recovery**, so an index saved mid-collection resumes collecting

✅ **Sparse spaces**, the postings and the term dictionary, under `spaces/<name>/`

✅ **A format version and a list of features**, so a directory holding something this build cannot read is refused, naming it, rather than misread

✅ **Atomic saves**, so a reader sees the whole previous index or the whole new one

✅ **A digest per JSON artefact and a length per binary one**, each checked on load, so a file that has changed since it was written is refused

✅ **A journal**, opened beside the directory on request, so every mutation since the last save is replayed when the directory opens

<br/>

### 💾 Saving an Index - .save()

Use the `.save()` method to persist your index to a `.zdb` directory:

```python
from zeusdb_vector_database import VectorDatabase
import numpy as np
import os

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=1536, space="cosine", expected_size=1000)

rng = np.random.default_rng(1)
vectors = rng.random((1000, 1536), dtype=np.float32)
index.add({
    "ids": [f"doc_{i}" for i in range(1000)],
    "embeddings": vectors,
    "metadatas": [{"category": f"cat_{i % 5}", "index": i} for i in range(1000)],
})

index.save("my_index.zdb")
print("saved:", sorted(os.listdir("my_index.zdb")))
```

*Output*
```
saved: ['config.json', 'hnsw_index.zdbgraph', 'manifest.json', 'mappings.bin', 'metadata.json']
```

<br />

### 📂 Loading an Index - .load()

Use the `.load()` method to restore a previously saved index:

```python
vdb = VectorDatabase()
loaded_index = vdb.load("my_index.zdb")

print("vectors:", loaded_index.get_vector_count())
print(loaded_index.info())

results = loaded_index.search(vectors[0].tolist(), top_k=3)
print("top hit:", results[0]["id"])
```

*Output*
```
vectors: 1000
HNSWIndex(dim=1536, space=cosine, m=16, ef_construction=200, expected_size=1000, vectors=1000, quantization=none)
top hit: doc_0
```

**Loading reads the saved graph back rather than rebuilding it**, so a reloaded index returns the same result pages as the index that was saved, with the same IDs and the same scores. Load time is proportional to the size of the directory rather than to the cost of building the index. A journaled directory adds the replay of every record in its journal, each at the cost of the `add()` that wrote it; see [Journaling an Index](#-journaling-an-index---journal_to).

The graph is rebuilt by re-inserting every record only when the saved graph cannot be used, which covers a directory whose graph links were damaged and one written by a release too old for this build to interpret. Set `ZEUSDB_LOAD_REBUILD_GRAPH=1` to ask for that rebuild on a directory whose graph is readable.

**A directory whose sparse space was declared with your own tokenizer needs it handed back**, as `vdb.load(path, tokenizer=tokenize)`. See [Text Search](#-text-search).

<br />

### 🗜️ Persistence with Product Quantization

A quantized index comes back quantized, with its codebook and training state intact:

```python
quantization_config = {
    "type": "pq",
    "subvectors": 8,
    "bits": 8,
    "training_size": 1000,
    "storage_mode": "quantized_with_raw",
}

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=1536, expected_size=2000,
                   quantization_config=quantization_config)

rng = np.random.default_rng(2)
index.add({
    "ids": [f"vec_{i}" for i in range(2000)],
    "embeddings": rng.random((2000, 1536), dtype=np.float32),
})

print("quantization active:", index.is_quantized())
index.save("quantized_index.zdb")

loaded_index = vdb.load("quantized_index.zdb")
print("quantization active after load:", loaded_index.is_quantized())
print("storage mode after load:", loaded_index.get_storage_mode())
print("saved:", sorted(os.listdir("quantized_index.zdb")))
```

*Output*
```
quantization active: True
quantization active after load: True
storage mode after load: quantized_active
saved: ['config.json', 'hnsw_index.zdbgraph', 'manifest.json', 'mappings.bin', 'metadata.json', 'pq_centroids.bin', 'quantization.json', 'vectors.bin']
```

A scalar index writes `int8_scales.zdbint8` in place of `pq_centroids.bin` and holds no `vectors.bin`.

<br/>

### 📁 Index Directory Structure
The `.save()` method creates a directory containing all index components:

```
my_index.zdb/
├── manifest.json           # Index metadata, its features and identity, the file inventory and, if journaled, the journal record
├── config.json             # HNSW configuration and index level metadata
├── mappings.bin            # Every record's id and internal id (framed binary)
├── metadata.json           # Per-record metadata (JSON format)
├── vectors.bin             # Raw vectors beside trained PQ codes
├── quantization.json       # Quantization configuration and training state (if enabled)
├── pq_centroids.bin        # Trained centroids (if PQ trained)
├── int8_scales.zdbint8     # One scale per dimension (if scalar quantization trained)
├── hnsw_index.zdbgraph     # HNSW graph structure and payload
└── spaces/                 # One directory per sparse space (if declared)
    └── <name>/
        ├── postings.zdbsparse  # Every live record's term ids and weights
        └── terms.zdbdict       # The term dictionary (text layers only)

my_index.zdb.zdbjournal/    # The journal, beside the directory (if journaled)
my_index.zdb.zdblock        # The lock a save, a load and a journal take
```

<br/>

### 🔄 Complete Save/Load Workflow
A full persistence lifecycle with integrity checks:

```python
from zeusdb_vector_database import VectorDatabase
import numpy as np

# === PHASE 1: CREATE AND POPULATE INDEX ===
vdb = VectorDatabase()
original_index = vdb.create("hnsw", dim=1536, space="cosine", expected_size=500)

rng = np.random.default_rng(42)
vectors = rng.random((500, 1536), dtype=np.float32)

original_index.add({
    "ids": [f"doc_{i:03d}" for i in range(500)],
    "embeddings": vectors,
    "metadatas": [
        {
            "category": ["science", "tech", "health", "finance"][i % 4],
            "priority": i % 10,
            "published": i % 2 == 0,
            "tags": ["important", "featured"] if i % 5 == 0 else ["standard"],
        }
        for i in range(500)
    ],
})

original_index.add_metadata({
    "dataset": "demo_collection",
    "created_by": "data_team",
    "version": "1.0",
})

query_vector = vectors[0].tolist()
original_results = original_index.search(query_vector, top_k=3)

# === PHASE 2: SAVE, THEN LOAD ===
original_index.save("demo_index.zdb")
loaded_index = vdb.load("demo_index.zdb")

# === PHASE 3: VERIFY INTEGRITY ===
assert loaded_index.get_vector_count() == original_index.get_vector_count()
assert loaded_index.info() == original_index.info()
assert loaded_index.get_all_metadata() == original_index.get_all_metadata()

loaded_results = loaded_index.search(query_vector, top_k=3)
assert [r["id"] for r in loaded_results] == [r["id"] for r in original_results]

filtered = loaded_index.search(
    query_vector,
    filter={"category": "science", "published": True},
    top_k=20,
)

print("records:", loaded_index.get_vector_count())
print("index metadata fields:", len(loaded_index.get_all_metadata()))
print("filtered hits:", len(filtered))
print("all checks passed")
```

*Output*
```
records: 500
index metadata fields: 3
filtered hits: 20
all checks passed
```

### 🧾 Journaling an Index - .journal_to()

`journal_to(path)` saves the index into `path` and records every mutation beside it from then on, so `load(path)` replays anything since the last save.

```python
index.journal_to("journaled.zdb")
index.checkpoint()   # save into the same directory and empty the journal
```

<br/>

### ⚠️ Important Notes on Persistence

- **Directory, not a file.** `.save()` creates a directory. You need write permission for the target location.

- **Atomic.** A save builds the new directory beside the target and renames it into place, so a reader sees the previous index or the new one and never a mixture. An interrupted save leaves the previous directory intact and loadable.

- **Overwriting is clean.** The new directory is built from nothing, so no file from an earlier save survives it.

- **Version compatibility.** This release saves format version 5.0.0 and reads directories from 1.x to 5.x.

- **Integrity checks on load.** A load checks the directory and its journal, and a refusal names what failed.

- **`save()` and `load()` print no progress.** Each step is an `info` or a `debug` log line, so a library caller sees nothing on stdout. Set `ZEUSDB_LOG_LEVEL=debug` to see the steps.

<br />

## 🏷️ Metadata Filtering

ZeusDB supports rich metadata with full type fidelity. Your metadata preserves the original Python data types, so integers stay integers and floats stay floats.

### 📘 Supported Types

| Type | Python Example | Notes |
|------|----------------|-------|
| **String** | `"Alice"` | Text data, IDs, categories |
| **Integer** | `42`, `2024` | Counts, years, IDs |
| **Float** | `4.5`, `29.99` | Ratings, prices, scores |
| **Boolean** | `True`, `False` | Flags, status indicators |
| **Null** | `None` | Missing or empty values |
| **Array** | `["ai", "science"]` | Tags, categories, lists |
| **Nested Object** | `{"key": "value"}` | Structured data |

Integers and floats compare by magnitude, so a stored integer `10` matches `{"eq": 10.0}` and `{"gte": 10.0}` alike. Booleans and strings do not cross into numbers.

<br/>

### 📘 Filter Operators Reference

A filter is a dict whose keys are field names, and all of them must hold. A field maps either to a plain value, which means equality, or to a dict of operators, all of which must hold. Three reserved keys, `$and`, `$or` and `$not`, compose whole filters rather than naming a field; see [Boolean composition](#-boolean-composition).

| Operator | Usage | Example | Description |
|----------|-------|---------|-------------|
| **Direct equality** | `{"field": value}` | `{"author": "Alice"}` | Equality for strings, numbers, booleans, null and arrays |
| `eq` | `{"eq": value}` | `{"source": {"eq": {"kind": "web"}}}` | Equality, including for nested objects |
| `ne` | `{"ne": value}` | `{"author": {"ne": "Alice"}}` | Not equal |
| `gt` | `{"gt": value}` | `{"rating": {"gt": 4.0}}` | Greater than (numeric) |
| `gte` | `{"gte": value}` | `{"year": {"gte": 2024}}` | Greater than or equal (numeric) |
| `lt` | `{"lt": value}` | `{"price": {"lt": 30}}` | Less than (numeric) |
| `lte` | `{"lte": value}` | `{"pages": {"lte": 100}}` | Less than or equal (numeric) |
| `contains` | `{"contains": value}` | `{"tags": {"contains": "ai"}}` | String contains substring, or array contains value |
| `startswith` | `{"startswith": value}` | `{"title": {"startswith": "The"}}` | String starts with substring |
| `endswith` | `{"endswith": value}` | `{"file": {"endswith": ".pdf"}}` | String ends with substring |
| `in` | `{"in": [values]}` | `{"lang": {"in": ["en", "es"]}}` | Value is in the provided array |
| `nin` | `{"nin": [values]}` | `{"lang": {"nin": ["en", "es"]}}` | Value is not in the provided array |
| `any` | `{"any": [values]}` | `{"tags": {"any": ["ai", "ml"]}}` | Array field shares at least one element with the provided array |
| `all` | `{"all": [values]}` | `{"tags": {"all": ["ai", "ml"]}}` | Array field holds every element of the provided array |
| `exists` | `{"exists": bool}` | `{"lang": {"exists": False}}` | Whether the record carries the field at all |
| `is_missing` | `{"is_missing": bool}` | `{"lang": {"is_missing": True}}` | The complement of `exists` |
| `is_null` | `{"is_null": bool}` | `{"lang": {"is_null": True}}` | The record carries the field and its value is null |

`any` and `all` exist because a field maps to one condition object, so it cannot carry `contains` twice. They ask their question of one field's array, where `$or` and `$and` compose whole filters across fields. On a field holding a plain value rather than an array, both read it as an array of one.

<br/>

### 🧩 Boolean composition

A filter is a conjunction of its keys. Three reserved keys compose whole filters instead of naming a field.

| Key | Takes | Means |
|-----|-------|-------|
| `$and` | a list of filters | every one of them holds |
| `$or` | a list of filters | at least one of them holds |
| `$not` | one filter | that filter does not hold |

**Precedence.** There is none to remember, because the structure is explicit. A filter is an AND of everything in it, fields and groups alike, so `{"a": 1, "$or": [...]}` means `a == 1` AND the disjunction. A group's branches are each a whole filter, so a branch carrying two fields conjoins them.

**Nesting.** Groups nest to 10 levels, counting the filter itself as level one. A filter deeper than that raises `ValueError`.

**Reserved keys.** Exactly `$and`, `$or` and `$not`. The `$` prefix is not reserved, so a field named `$price` still filters. A field literally named `$or`, `$and` or `$not` cannot be filtered on, and a filter naming it raises.

**The empty cases.** `{"$and": []}` matches every record and `{"$or": []}` matches none.

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=4, space="l2")
index.add([
    {"id": "d1", "values": [0.1, 0.1, 0.1, 0.1],
     "metadata": {"lang": "en", "tier": "gold", "year": 2024}},
    {"id": "d2", "values": [0.2, 0.2, 0.2, 0.2],
     "metadata": {"lang": "es", "tier": "free", "year": 2023}},
    {"id": "d3", "values": [0.3, 0.3, 0.3, 0.3],
     "metadata": {"lang": "fr", "tier": "gold", "year": 2026}},
    {"id": "d4", "values": [0.4, 0.4, 0.4, 0.4],
     "metadata": {"tier": "free", "year": 2025}},
])
q = [0.1, 0.1, 0.1, 0.1]


def matched(filter):
    return sorted(hit["id"] for hit in index.search(vector=q, filter=filter, top_k=10))


# Either language. A flat filter cannot ask this, because one field maps to one
# condition and two conditions on it are conjoined.
print(matched({"$or": [{"lang": "en"}, {"lang": "es"}]}))

# Gold tier, and either recent or English. A branch is a whole filter, so the
# second one carries two fields and conjoins them.
print(matched({"tier": "gold",
               "$or": [{"year": {"gte": 2026}}, {"lang": "en"}]}))

# Not free tier. This is what `ne` does here, since every record has a tier.
print(matched({"$not": {"tier": "free"}}))

# Records with no lang field at all.
print(matched({"$not": {"lang": {"all": []}}}))

# None of these, which is a negated disjunction over a group.
print(matched({"$not": {"$or": [{"lang": "es"}, {"tier": "gold"}]}}))
```

*Output*
```
['d1', 'd2']
['d1', 'd3']
['d1', 'd3']
['d4']
['d4']
```

<br/>

### 💡 Practical Filter Examples

The examples below all run against this index:

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=4, space="l2")
index.add([
    {"id": "doc_1", "values": [0.1, 0.1, 0.1, 0.1], "metadata": {
        "author": "Alice", "rating": 4.5, "year": 2024, "price": 29.99,
        "published": True, "tags": ["ai", "science"], "title": "The Guide",
        "filename": "report.pdf", "lang": "en"}},
    {"id": "doc_2", "values": [0.2, 0.2, 0.2, 0.2], "metadata": {
        "author": "Bob", "rating": 3.0, "year": 2023, "price": 45.00,
        "published": False, "tags": ["cooking"], "title": "A Book",
        "filename": "notes.txt", "lang": "es"}},
    {"id": "doc_3", "values": [0.3, 0.3, 0.3, 0.3], "metadata": {
        "author": "Charlie", "rating": 5.0, "year": 2026, "price": 25.00,
        "published": True, "tags": ["ai"], "title": "Theory",
        "filename": "paper.pdf", "lang": "fr"}},
])
query_embedding = [0.1, 0.1, 0.1, 0.1]
```

#### ✔️ The filter chooses what is ranked, so `top_k` is just the page size

```python
def matched(filter, top_k=10):
    return [hit["id"] for hit in index.search(vector=query_embedding, filter=filter, top_k=top_k)]

# doc_3 is the furthest of the three from the query, and it is still the only
# thing the filter admits, so it is what a page of one holds
print(matched({"author": "Charlie"}, top_k=1))
print(matched({"author": "Charlie"}, top_k=10))
```

*Output*
```
['doc_3']
['doc_3']
```

Where a filter matches up to 5,000 records, the search ranks every one of them, so one matching fewer records than `top_k` returns that many results, and one matching none returns an empty list. Where a filter matches more, the search goes through the graph, and ranks the matching records that it reaches.

#### ✔️ Common filters

```python
# Find high-quality recent documents
print(matched({"published": True, "rating": {"gte": 4.0}, "year": {"gte": 2024}}))

# Find documents by specific authors
print(matched({"author": {"in": ["Alice", "Bob"]}}))

# Find AI-related content
print(matched({"tags": {"contains": "ai"}}))

# Find documents in a price range
print(matched({"price": {"gte": 20.0, "lte": 40.0}}))

# Find documents with a specific file type
print(matched({"filename": {"endswith": ".pdf"}}))

# Match on a title prefix
print(matched({"title": {"startswith": "The"}}))

# Exclude an author
print(matched({"author": {"ne": "Alice"}}))

# Match a whole array
print(matched({"tags": ["ai"]}))

# Either a top rating or a recent year, which needs a disjunction
print(matched({"$or": [{"rating": {"gte": 5.0}}, {"year": {"gte": 2024}}]}))

# Published, and either English or cheap
print(matched({"published": True,
               "$or": [{"lang": "en"}, {"price": {"lt": 26.0}}]}))

# Everything except Bob's, including any record with no author at all
print(matched({"$not": {"author": "Bob"}}))
```

*Output*
```
['doc_1', 'doc_3']
['doc_1', 'doc_2']
['doc_1', 'doc_3']
['doc_1', 'doc_3']
['doc_1', 'doc_3']
['doc_1', 'doc_3']
['doc_2', 'doc_3']
['doc_3']
['doc_1', 'doc_3']
['doc_1', 'doc_3']
['doc_1', 'doc_3']
```

---

<br/>

## 🔎 Sparse and Hybrid Search

### 🔤 Text Search

A sparse space indexes term counts beside the dense vectors. Declare it with a tokenizer and records carry a `text` field, which the tokenizer splits and the space counts.

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=4, sparse={"tokenizer": "simple"})

index.add([
    {"id": "d1", "values": [0.1, 0.1, 0.1, 0.1],
     "text": "the quick brown fox jumps over the lazy dog"},
    {"id": "d2", "values": [0.2, 0.2, 0.2, 0.2],
     "text": "a quick brown dog outpaces a lazy fox"},
    {"id": "d3", "values": [0.3, 0.3, 0.3, 0.3],
     "text": "the rain in spain falls mainly on the plain"},
])

for hit in index.query(arms=[{"text": "quick fox"}], top_k=2):
    print(hit["id"], round(hit["score"], 4))
```

*Output*
```
d2 0.9705
d1 0.9254
```

| Key | Takes | Means |
|-----|-------|-------|
| `tokenizer` | `"simple"` or a callable | How a text becomes terms. Declaring it makes the space a text layer |
| `weighting` | `"dot"`, `"bm25"`, or a dict | How a term count scores. Defaults to `bm25` where a tokenizer is declared. `{"type": "bm25", "k1": 1.5, "b": 0.6}` sets the parameters, which otherwise take 1.2 and 0.75 |
| `name` | a string | The directory the space saves under. Defaults to `sparse` |

**Scores are similarities.** Higher is better, unlike the dense `search()`, whose scores are distances. A space with a text layer takes `text` and refuses `sparse`.

<br/>

**The built-in tokenizer** splits on anything that is not a letter or a digit and lowercases. It does no stemming, no stopword removal and no segmentation of a script written without spaces, so `state-of-the-art` is four terms and `don't` is two. A caller who needs more supplies their own.

```python
def tokenize(text):
    return [w.strip(".,!?").lower() for w in text.split() if len(w) > 2]

index = vdb.create("hnsw", dim=4, sparse={"tokenizer": tokenize})
index.add({"id": "d1", "values": [0.1, 0.1, 0.1, 0.1],
           "text": "The quick brown fox."})

print(index.get_stats()["term_count"])
```

*Output*
```
4
```

A tokenizer takes a `str` and returns an iterable of `str`, one per term, in order and with every repeat, since the count is what the space stores. An exception it raises comes back as itself from `query()`, and from `add()` as that record's error naming the class.

<br/>

**Reopening an index built with your own tokenizer** needs the same tokenizer handed back, because the directory records that one was used and cannot reproduce it.

```python
index.save("my_index.zdb")

reopened = vdb.load("my_index.zdb", tokenizer=tokenize)
```

`vdb.load("my_index.zdb")` on such a directory raises, since the directory records that a tokenizer of your own was used and cannot reproduce it. It records nothing that identifies which one, so a different callable opens it without complaint and tokenizes queries its own way. An index built with `"simple"` reopens with nothing handed.

---

<br/>

### 🧮 Sparse Vectors

A caller running their own sparse encoder declares the space without a tokenizer and supplies the pairs directly. The dimensions are the caller's own term ids and the values are the caller's own weights.

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=4, sparse={"name": "encoder"})

index.add([
    {"id": "d1", "values": [0.1, 0.1, 0.1, 0.1],
     "sparse": {"dims": [12, 977, 4021], "values": [0.41, 1.20, 0.08]}},
    {"id": "d2", "values": [0.2, 0.2, 0.2, 0.2],
     "sparse": {"dims": [12, 350], "values": [0.90, 0.15]}},
])

hits = index.query(
    arms=[{"sparse": {"dims": [12, 977], "values": [0.9, 0.3]}}],
    top_k=2,
)
for hit in hits:
    print(hit["id"], round(hit["score"], 4))
```

*Output*
```
d2 0.81
d1 0.729
```

| Key | Takes | Means |
|-----|-------|-------|
| `dims` | a list of integers | Term ids, strictly increasing |
| `values` | a list of numbers | The weight of each term |

**The default weighting is `dot`**, which is the sum of products, and it leaves a trained encoder's weights alone. A space declared this way takes `sparse` and refuses `text`.

<br/>

**A caller counting terms themselves** declares `"weighting": "bm25"` and supplies raw counts. The engine then applies the saturation, the length normalisation and the rarity over the records the query admits.

```python
index = vdb.create("hnsw", dim=4, sparse={"name": "counts", "weighting": "bm25"})

index.add({"id": "d1", "values": [0.1, 0.1, 0.1, 0.1],
           "sparse": {"dims": [3, 9, 41], "values": [2.0, 1.0, 1.0]}})
```

Under `bm25` a value must be a whole number above zero, since a term frequency is a count. A trained encoder's weight is refused with the value named, which is what tells you the space wants `dot` instead.

---

<br/>

### 🔀 Hybrid Search

`query()` runs several arms over one set of candidates and fuses their pages by rank. An arm is a dense vector, a sparse vector or a text, and every arm shares the filter.

```python
from zeusdb_vector_database import VectorDatabase

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=4, space="l2", sparse={"tokenizer": "simple"})

index.add([
    {"id": "d1", "values": [0.1, 0.1, 0.1, 0.1],
     "text": "the quick brown fox", "metadata": {"lang": "en"}},
    {"id": "d2", "values": [0.9, 0.9, 0.9, 0.9],
     "text": "a lazy brown dog", "metadata": {"lang": "en"}},
    {"id": "d3", "values": [0.2, 0.2, 0.2, 0.2],
     "text": "un renard brun rapide", "metadata": {"lang": "fr"}},
])

hits = index.query(
    arms=[{"vector": [0.1, 0.1, 0.1, 0.1]}, {"text": "quick fox"}],
    filter={"lang": "en"},
    top_k=2,
)
for hit in hits:
    print(hit["id"], round(hit["score"], 4),
          [(c["arm"], c["rank"]) for c in hit["contributions"]])
```

*Output*
```
d1 0.0328 [(0, 1), (1, 1)]
d2 0.0161 [(0, 2)]
```

| Argument | Takes | Means |
|----------|-------|-------|
| `arms` | a list of dicts | One to eight arms. Each names `vector`, `sparse` or `text` |
| `filter` | a filter | Applied once, to every arm |
| `top_k` | an integer | The page size |
| `fetch` | an integer | What each arm contributes. Defaults to `top_k` for one arm and five times it for several, up to 65,536 |
| `fusion` | `"rrf"` or a dict | How the pages combine. `{"type": "rrf", "k": 60.0}` sets the constant |

**A hit carries its rank and score on every arm's page it appeared on**, under `contributions`, indexed by the arm's position in `arms`. A fused score is a rank sum and means nothing on its own, which is what the contributions are for.

<br/>

**An arm takes the options its own kind takes.** A dense arm takes `ef_search` and `rerank` as `search()` does, and a sparse or text arm takes `idf`.

```python
hits = index.query(
    arms=[
        {"vector": [0.1, 0.1, 0.1, 0.1], "ef_search": 200},
        {"text": "quick fox", "idf": "global"},
    ],
    top_k=2,
    fusion={"type": "rrf", "k": 30.0},
)
```

| Key | On | Means |
|-----|----|-------|
| `ef_search` | a dense arm | The search width, as `search()` takes it |
| `rerank` | a dense arm | Candidates fetched per result of the arm before rescoring against raw vectors, as `search()` takes it |
| `idf` | a sparse or text arm | Applies under `bm25`. `"corpus"` counts term rarity over the records the filter admits, `"global"` over every record. Defaults to `"corpus"` |

`query()` is the shape to reach for whenever more than one arm is in play.

---

<br/>

### 📊 Statistics

An index holding a sparse space reports it in `get_stats()` beside the dense figures.

```python
stats = index.get_stats()
for key in ("sparse_space", "sparse_weighting", "sparse_records",
            "sparse_postings", "sparse_memory_mb"):
    print(key, stats[key])
```

*Output*
```
sparse_space sparse
sparse_weighting bm25
sparse_records 3
sparse_postings 12
sparse_memory_mb 0.00
```

| Key | Means |
|-----|-------|
| `sparse_space` | The space's name |
| `sparse_weighting` | `dot` or `bm25` |
| `sparse_records` | Records the space holds, which may be fewer than the index holds |
| `sparse_postings` | Entries across every record, one per distinct term per record, `sparse_dead_postings` among them |
| `sparse_dead_postings` | Postings left by removed records. Under the default `lazy` unlink a list is rewritten without them once more than `lazy_threshold_percent` of it is dead, 10 by default, and `eager` leaves none. `compact()`, `rebuild()` and quantization training drop the rest, and so does a removal once the records removed since the last drop outnumber both 4,096 and the records held. A saved directory holds none |
| `sparse_memory_mb` | What the postings and their index hold |
| `sparse_tokenizer` | `simple` or `external`, on a text layer alone |
| `term_count` | Distinct terms the dictionary holds, on a text layer alone |
| `dictionary_memory_mb` | What the dictionary holds, on a text layer alone |

**These keys are present on a sparse index and absent otherwise**, and `total_memory_mb` sums them in. A journaled index carries `journal_` keys the same way; see [Inspect index statistics](#️-inspect-index-statistics).

<br />

## 📝 Logging

ZeusDB Vector Database includes structured logging that works automatically out of the box while providing customization for advanced users.

### 🚀 Basic Usage - it just works!

**For most users, logging works automatically with sensible defaults:**

<!-- zeusdb:skip -->
```python
from zeusdb_vector_database import VectorDatabase
# Logging is automatically configured, no setup required

vdb = VectorDatabase()
index = vdb.create("hnsw", dim=1536)

# Operations are automatically logged with structured data
result = index.add({"ids": ids, "embeddings": vectors})
results = index.search(query_vector, top_k=5)
```

**What you get automatically:**
- ✅ **Quiet by default**, nothing below a warning outside Jupyter
- ✅ **Environment detection**, appropriate defaults for dev, prod, testing, CI and notebooks
- ✅ **Structured JSON logs** in production environments
- ✅ **Human-readable logs** in development environments
- ✅ **Operation timing** on index creation, additions, training, compaction and saves at `info`, and on searches at `debug`
- ✅ **Cross-platform compatibility**

`save()` and `load()` write their progress here too, at `info` and `debug`, so they print nothing on stdout.

### ⚙️ Intermediate Usage (Environment Variables)

**Control logging behavior with environment variables:**

#### Quick Development Debugging
```bash
export ZEUSDB_LOG_LEVEL=debug
python your_app.py
```

#### Production JSON Logging
```bash
export ZEUSDB_LOG_LEVEL=error
export ZEUSDB_LOG_FORMAT=json
export ZEUSDB_LOG_TARGET=file
export ZEUSDB_LOG_FILE=/var/log/zeusdb/app.log
python your_app.py
```

#### Environment Variables Reference

| Variable | Options | Default | Description |
|----------|---------|---------|-------------|
| `ZEUSDB_LOG_LEVEL` | `trace`, `debug`, `info`, `warn`, `error` | `warn` (dev), `error` (prod) | Controls log verbosity. `warning` and `warn` are the same level, and the engine reads `critical`, `fatal`, `err` and `error` as `error`. An unrecognised name falls back to the default. |
| `ZEUSDB_LOG_FORMAT` | `human`, `json` | `human` (dev), `json` (prod) | Output format |
| `ZEUSDB_LOG_TARGET` | `stdout`, `stderr`, `file` | `stderr`, or `file` where `ZEUSDB_LOG_FILE` is set and not empty | Where the engine's records go |
| `ZEUSDB_LOG_FILE` | `/path/to/file.log` | `zeusdb.log` | Log file path, written as given. A path that names a folder, such as `.` or `logs/`, cannot be opened as the log file |
| `ZEUSDB_LOG_ROTATION` | `daily`, `never` | `never` | With `daily`, a UTC date is appended to the file name |
| `ZEUSDB_LOG_CONSOLE` | `true`, `false` | Auto-detected | `true` sends the Python layer's records to stderr, and `false` keeps them off it only where the Python layer writes a log file it can open. The engine's records follow `ZEUSDB_LOG_TARGET`, or go to stderr where the log file cannot be opened |
| `ZEUSDB_DISABLE_AUTO_LOGGING` | `true`, `1`, `yes` | unset | Skip automatic configuration entirely |
| `RUST_LOG` | a filter directive, such as `zeusdb_vector_database=debug` | unset | Overrides `ZEUSDB_LOG_LEVEL` for the Rust layer |

#### Smart Environment Detection
The system detects your environment and applies appropriate defaults:

- **🏭 Production** (`ENVIRONMENT=production`, or Kubernetes or Docker markers): ERROR level, JSON format, to stderr unless `ZEUSDB_LOG_FILE` names a file that can be opened
- **💻 Development** (default): WARNING level, human format, console output
- **🧪 Testing** (`ENVIRONMENT=testing`, `PYTEST_CURRENT_TEST`, or `pytest` imported): CRITICAL level, minimal output
- **📓 Jupyter** (`JUPYTER_SERVER_ROOT`, `JPY_PARENT_PID`, or IPython imported): INFO level, human format
- **🔄 CI/CD** (`CI`, `GITHUB_ACTIONS`, `GITLAB_CI`): WARNING level, human format for readability

A valid value of an environment variable overrides the detected default, and an unrecognized one falls back to it.

### 🔧 Advanced Usage (Programmatic Control)

**For enterprise environments with existing logging infrastructure:**

#### Option 1: Disable Auto-Configuration
<!-- zeusdb:skip -->
```python
import os
os.environ["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"

# Now configure your own logging before importing ZeusDB
import logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

from zeusdb_vector_database import VectorDatabase  # Will respect your existing logging setup
```

#### Option 2: Programmatic Initialization
<!-- zeusdb:skip -->
```python
import os
os.environ["ZEUSDB_DISABLE_AUTO_LOGGING"] = "1"

import zeusdb_vector_database

# JSON to stdout
success = zeusdb_vector_database.init_logging(level="info")

# OR JSON to a directory of daily rotating files. Pick one, not both.
# success = zeusdb_vector_database.init_file_logging(
#     log_dir="/var/log/myapp",
#     level="debug",
#     file_prefix="zeusdb"
# )

print("initialized:", success)

vdb = zeusdb_vector_database.VectorDatabase()
```

**Only the first initializer to run takes effect**, and `zeusdb_vector_database.is_logging_initialized()` reports whether logging is set up. A file target is flushed when the process exits normally. `zeusdb_vector_database.shutdown_logging()` writes the waiting log records and closes the file, so make it your last ZeusDB call.

### 🔍 Monitoring and Observability

Each operation the table lists ends with a record that carries `operation` and `duration_ms`. The default level is `warn` in development and `error` in production, so set `ZEUSDB_LOG_LEVEL=info` to see these records, or `debug` to include searches.

| Record | Level | Carries |
| --- | --- | --- |
| `index_creation_complete` | `info` | the configuration and `duration_ms` |
| `add_vectors_complete` | `info` | `total_inserted`, `total_errors`, `success_rate`, `duration_ms`, `final_storage_mode` |
| `pq_training_complete`, `int8_training_complete` | `info` | `duration_ms` |
| `compact_complete` | `info` | `nodes_before`, `nodes_after`, `nodes_reclaimed`, `live_records`, `duration_ms` |
| `save_complete` | `info` | `path` and `duration_ms`, which is also how long the save held writes |
| `search_complete`, `query_complete` | `debug` | `results_count` and `duration_ms` |

### 🎯 Best Practices

#### Development
```bash
export ZEUSDB_LOG_LEVEL=debug
export ZEUSDB_LOG_FORMAT=human
```

#### Staging
```bash
export ZEUSDB_LOG_LEVEL=info
export ZEUSDB_LOG_FORMAT=json
export ZEUSDB_LOG_TARGET=file
export ZEUSDB_LOG_FILE=logs/zeusdb-staging.log
export ZEUSDB_LOG_ROTATION=daily
```

#### Production
```bash
export ENVIRONMENT=production
export ZEUSDB_LOG_LEVEL=error
export ZEUSDB_LOG_FORMAT=json
export ZEUSDB_LOG_TARGET=file
export ZEUSDB_LOG_FILE=/var/log/zeusdb/production.log
export ZEUSDB_LOG_ROTATION=daily
```

<br/>

## 📄 License

This project is licensed under the Apache License 2.0.
