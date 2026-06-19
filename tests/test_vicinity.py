from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from orjson import JSONEncodeError

from vicinity import ConsistencyError, Vicinity
from vicinity.backends.bm25 import BM25Backend
from vicinity.datatypes import Backend, HybridResultItem

BackendType = tuple[Backend, str]


def test_vicinity_init(backend_type: BackendType, items: list[str], vectors: np.ndarray) -> None:
    """
    Test Vicinity.init.

    :param backend_type: The backend type to use.
    :param items: A list of item names.
    :param vectors: An array of vectors.
    """
    backend = backend_type[0]
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=backend)
    assert len(vicinity) == len(items)
    assert vicinity.items == items
    assert vicinity.dim == vectors.shape[1]

    vectors = np.random.default_rng(42).random((len(items) - 1, 5))

    with pytest.raises(ValueError):
        vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=backend)


def test_vicinity_from_vectors_and_items(backend_type: BackendType, items: list[str], vectors: np.ndarray) -> None:
    """
    Test Vicinity.from_vectors_and_items.

    :param backend_type: The backend type to use.
    :param items: A list of item names.
    :param vectors: An array of vectors.
    """
    backend = backend_type[0]
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=backend)

    assert len(vicinity) == len(items)
    assert vicinity.items == items
    assert vicinity.dim == vectors.shape[1]


def test_vicinity_query(vicinity_instance: Vicinity, query_vector: np.ndarray) -> None:
    """
    Test Vicinity.query.

    :param vicinity_instance: A Vicinity instance.
    :param query_vector: A query vector.
    """
    results = vicinity_instance.query(query_vector, k=2)

    assert len(results) == 1

    results = vicinity_instance.query(np.stack([query_vector, query_vector]), k=2)

    assert results[0] == results[1]


def test_vicinity_query_threshold(vicinity_instance: Vicinity, query_vector: np.ndarray) -> None:
    """
    Test Vicinity.query_threshold method.

    :param vicinity_instance: A Vicinity instance.
    :param query_vector: A query vector.
    """
    results = vicinity_instance.query_threshold(query_vector, threshold=0.7)

    assert len(results) >= 1

    results = vicinity_instance.query_threshold(np.stack([query_vector, query_vector]), threshold=0.7)

    assert results[0] == results[1]


def test_vicinity_insert(vicinity_instance: Vicinity, query_vector: np.ndarray) -> None:
    """
    Test Vicinity.insert method.

    :param backend_type: The backend type to use.
    :param vicinity_instance: A Vicinity instance.
    :param query_vector: A query vector.
    """
    if vicinity_instance.backend.backend_type in {Backend.HNSW, Backend.ANNOY, Backend.PYNNDESCENT}:
        # Skip insert for HNSW or Annoy backends.
        return
    new_item = ["item10001"]
    new_vector = query_vector
    vicinity_instance.insert(new_item, new_vector[None, :])

    results = vicinity_instance.query(query_vector, k=50)

    returned_items = [item for item, _ in results[0]]
    assert "item10001" in returned_items


def test_vicinity_delete(vicinity_instance: Vicinity, items: list[str], vectors: np.ndarray) -> None:
    """
    Test Vicinity.delete method by verifying that the vector for a deleted item is not returned in subsequent queries.

    :param vicinity_instance: A Vicinity instance.
    :param items: List of item names.
    :param vectors: Array of vectors corresponding to items.
    """
    if vicinity_instance.backend.backend_type != Backend.BASIC:
        # Skip delete for non-basic backends
        return

    # Get the vector corresponding to "item2"
    item2_index = items.index("item2")
    item2_vector = vectors[item2_index]

    # Delete "item2" from the Vicinity instance
    vicinity_instance.delete(["item2"])

    # Ensure "item2" is no longer in the items list
    assert "item2" not in vicinity_instance.items

    # Query using the vector of "item2"
    results = vicinity_instance.query(item2_vector, k=5)
    returned_items = [item for item, _ in results[0]]

    # Check that "item2" is not in the results
    assert "item2" not in returned_items


def test_vicinity_save_and_load(tmp_path: Path, vicinity_instance: Vicinity) -> None:
    """
    Test Vicinity.save and Vicinity.load.

    :param tmp_path: Temporary directory provided by pytest.
    :param vicinity_instance: A Vicinity instance.
    """
    save_path = tmp_path / "vicinity_data"
    vicinity_instance.save(save_path)
    assert vicinity_instance.vector_store is None

    v = Vicinity.load(save_path)
    assert v.vector_store is None


def test_vicinity_save_and_load_vector_store(tmp_path: Path, vicinity_instance_with_stored_vectors: Vicinity) -> None:
    """
    Test Vicinity.save and Vicinity.load.

    :param tmp_path: Temporary directory provided by pytest.
    :param vicinity_instance: A Vicinity instance.
    """
    save_path = tmp_path / "vicinity_data"
    vicinity_instance_with_stored_vectors.save(save_path)

    assert (save_path / "store").exists()
    assert (save_path / "store" / "vectors.npy").exists()

    v = Vicinity.load(save_path)
    assert v.vector_store is not None


def test_vicinity_save_and_load_non_serializable_items(
    tmp_path: Path, non_serializable_items: list[str], vectors: np.ndarray
) -> None:
    """
    Test Vicinity.save and Vicinity.load with non-serializable items.

    :param tmp_path: Temporary directory provided by pytest.
    :param non_serializable_items: A list of non-serializable items.
    """
    vicinity = Vicinity.from_vectors_and_items(vectors=vectors, items=non_serializable_items)
    save_path = tmp_path / "vicinity_data"
    with pytest.raises(JSONEncodeError):
        vicinity.save(save_path)


def test_index_vector_store(vicinity_with_basic_backend_and_store: Vicinity, vectors: np.ndarray) -> None:
    """
    Index vectors in the Vicinity instance.

    :param vicinity_instance: A Vicinity instance.
    :param vectors: Array of vectors to index.
    """
    v = vicinity_with_basic_backend_and_store.get_vector_by_index(0)
    assert np.allclose(v, vectors[0])

    idx = [0, 1, 2, 3, 4, 10]
    v = vicinity_with_basic_backend_and_store.get_vector_by_index(idx)
    assert np.allclose(v, vectors[idx])

    with pytest.raises(ValueError):
        vicinity_with_basic_backend_and_store.get_vector_by_index([10_000])

    with pytest.raises(ValueError):
        vicinity_with_basic_backend_and_store.get_vector_by_index([-1])


def test_vicinity_insert_duplicate(items: list[str], vicinity_instance: Vicinity, query_vector: np.ndarray) -> None:
    """
    Test that Vicinity.insert raises ValueError when inserting duplicate items.

    :param vicinity_instance: A Vicinity instance.
    :raises ValueError: If inserting items that already exist.
    """
    new_vector = query_vector

    with pytest.raises(ValueError):
        vicinity_instance.insert(items[0], new_vector[None, :])


def test_vicinity_delete_nonexistent(vicinity_instance: Vicinity) -> None:
    """
    Test that Vicinity.delete raises ValueError when deleting non-existent items.

    :param vicinity_instance: A Vicinity instance.
    :raises ValueError: If deleting items that do not exist.
    """
    if vicinity_instance.backend.backend_type != Backend.BASIC:
        # Skip delete for non-basic backends
        return
    with pytest.raises(ValueError):
        vicinity_instance.delete(["item10002"])


def test_vicinity_insert_with_store(vicinity_with_basic_backend_and_store: Vicinity) -> None:
    """
    Test that Vicinity.insert raises ValueError when trying to insert vectors into a Vicinity instance with stored vectors.

    :param vicinity_with_basic_backend_and_store: A Vicinity instance with stored vectors.
    """
    new_item = ["item10002"]
    new_vector = np.full((1, vicinity_with_basic_backend_and_store.dim), 0.5)

    vicinity_with_basic_backend_and_store.insert(new_item, new_vector)
    assert vicinity_with_basic_backend_and_store.vector_store is not None
    assert len(vicinity_with_basic_backend_and_store) == len(vicinity_with_basic_backend_and_store.vector_store)


def test_vicinity_delete_with_store(vicinity_with_basic_backend_and_store: Vicinity) -> None:
    """
    Test Vicinity.delete method by verifying that the vector for a deleted item is not returned in subsequent queries.

    :param vicinity_with_basic_backend_and_store: A Vicinity instance.
    """
    assert vicinity_with_basic_backend_and_store.vector_store is not None
    # Delete "item2" from the Vicinity instance
    vicinity_with_basic_backend_and_store.delete(["item2"])

    # Ensure "item2" is no longer in the items list
    assert "item2" not in vicinity_with_basic_backend_and_store.items
    assert len(vicinity_with_basic_backend_and_store) == len(vicinity_with_basic_backend_and_store.vector_store)


def test_vicinity_insert_mismatched_lengths(vicinity_instance: Vicinity, query_vector: np.ndarray) -> None:
    """
    Test that Vicinity.insert raises ValueError when tokens and vectors lengths do not match.

    :param vicinity_instance: A Vicinity instance.
    :raises ValueError: If tokens and vectors lengths differ.
    """
    new_items = ["item10002", "item10003"]
    new_vector = query_vector

    with pytest.raises(ValueError):
        vicinity_instance.insert(new_items, new_vector[None, :])


def test_vicinity_insert_wrong_dimension(vicinity_instance: Vicinity) -> None:
    """
    Test that Vicinity.insert raises ValueError when inserting vectors of incorrect dimension.

    :param vicinity_instance: A Vicinity instance.
    :raises ValueError: If vectors have wrong dimension.
    """
    new_item = ["item10002"]
    new_vector = np.array([[0.5, 0.5, 0.5]])

    with pytest.raises(ValueError):
        vicinity_instance.insert(new_item, new_vector)


def test_vicinity_delete_and_query(vicinity_instance: Vicinity, items: list[str], vectors: np.ndarray) -> None:
    """
    Test Vicinity's delete and query methods together to ensure that indices are correctly handled after deletions.

    :param vicinity_instance: A Vicinity instance.
    :param items: List of item names.
    :param vectors: Array of vectors corresponding to items.
    """
    if vicinity_instance.backend.backend_type != Backend.BASIC:
        # Skip delete for non-basic backends
        return

    # Delete some items from the Vicinity instance
    non_existing_items_indices = [0, 1, 2]
    items_to_delete = [items[i] for i in non_existing_items_indices]
    vicinity_instance.delete(items_to_delete)

    # Ensure the items are no longer in the items list
    for item in items_to_delete:
        assert item not in vicinity_instance.items

    # Query using a vector of an item that wasn't deleted
    existing_item_index = 3
    item3_vector = vectors[existing_item_index]

    results = vicinity_instance.query(item3_vector, k=10)
    returned_items = [item for item, _ in results[0]]

    # Check that the queried item is in the results
    assert items[existing_item_index] in returned_items


def test_vicinity_evaluate(vicinity_instance: Vicinity, vectors: np.ndarray) -> None:
    """
    Test the evaluate method of the Vicinity instance.

    :param vicinity_instance: A Vicinity instance.
    :param vectors: The full dataset vectors used to build the index.
    """
    query_vectors = vectors[:10]
    qps, recall = vicinity_instance.evaluate(vectors, query_vectors)

    # Ensure the QPS and recall values are within valid ranges
    assert qps > 0
    assert 0 <= recall <= 1

    # Test with an unsupported metric
    vicinity_instance.backend.arguments.metric = "manhattan"
    with pytest.raises(ValueError):
        vicinity_instance.evaluate(vectors, query_vectors)


def test_query_hybrid_dense_only(vicinity_with_basic_backend_and_store: Vicinity, query_vector: np.ndarray) -> None:
    """Test query_hybrid with only dense vectors (no sparse results)."""
    results = vicinity_with_basic_backend_and_store.query_hybrid(vectors=query_vector, k=5)
    assert len(results) == 1
    assert len(results[0]) == 5
    for item in results[0]:
        assert isinstance(item, HybridResultItem)
        assert item.dense_score is not None
        assert item.sparse_score is None
        assert abs(item.score - (1.0 - item.dense_score)) < 1e-9


def test_query_hybrid_sparse_only(vicinity_with_basic_backend_and_store: Vicinity) -> None:
    """Test query_hybrid with only sparse results (no dense vectors)."""
    sparse_results = [[("item1", 0.9), ("item2", 0.5)]]
    results = vicinity_with_basic_backend_and_store.query_hybrid(sparse_results=sparse_results, k=10)
    assert len(results) == 1
    assert len(results[0]) == 2
    for item in results[0]:
        assert item.dense_score is None
        assert item.sparse_score is not None
        assert item.score == item.sparse_score


def test_query_hybrid_both(query_vector: np.ndarray) -> None:
    """Test query_hybrid with both dense and sparse results."""
    items = [f"item{i}" for i in range(50)]
    vectors = np.random.default_rng(42).random((50, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC, store_vectors=True)
    sparse_results = [[("item1", 0.8), ("item3", 0.3)]]
    results = vicinity.query_hybrid(
        vectors=query_vector, sparse_results=sparse_results, dense_weight=0.7, sparse_weight=0.3, k=5
    )
    assert len(results) == 1
    for item in results[0]:
        assert isinstance(item, HybridResultItem)


def test_query_hybrid_neither(vicinity_with_basic_backend_and_store: Vicinity) -> None:
    """Test query_hybrid raises ValueError when neither vectors nor sparse_results are provided."""
    with pytest.raises(ValueError, match="At least one"):
        vicinity_with_basic_backend_and_store.query_hybrid()


def test_bm25_backend_from_vectors() -> None:
    """Test BM25Backend creation from TF vectors."""
    rng = np.random.default_rng(42)
    tf_vectors = rng.integers(0, 5, size=(100, 20)).astype(np.float64)
    items = [f"doc{i}" for i in range(100)]
    backend = BM25Backend.from_vectors(tf_vectors)
    assert len(backend) == 100
    assert backend.dim == 20
    assert backend.backend_type == Backend.BM25

    vicinity = Vicinity(items, backend)
    query = rng.integers(0, 3, size=(1, 20)).astype(np.float64)
    results = vicinity.query(query, k=5)
    assert len(results) == 1
    assert len(results[0]) == 5


def test_bm25_backend_from_inverted_index() -> None:
    """Test BM25Backend creation from inverted index."""
    inverted_index = {
        "apple": [0, 2, 4],
        "banana": [1, 3],
        "cherry": [0, 1, 4],
    }
    doc_ids = ["doc0", "doc1", "doc2", "doc3", "doc4"]
    backend = BM25Backend.from_inverted_index(inverted_index, doc_ids)
    assert len(backend) == 5
    assert backend.backend_type == Backend.BM25

    vicinity = Vicinity(doc_ids, backend)
    vocab = sorted(inverted_index.keys())
    term_to_idx = {t: i for i, t in enumerate(vocab)}
    query_tf = np.zeros((1, len(vocab)), dtype=np.float64)
    query_tf[0, term_to_idx["apple"]] = 1.0
    query_tf[0, term_to_idx["cherry"]] = 1.0
    results = vicinity.query(query_tf, k=3)
    assert len(results) == 1
    assert len(results[0]) == 3


def test_bm25_backend_save_load(tmp_path: Path) -> None:
    """Test BM25Backend save and load."""
    rng = np.random.default_rng(42)
    tf_vectors = rng.integers(0, 5, size=(50, 10)).astype(np.float64)
    items = [f"doc{i}" for i in range(50)]
    backend = BM25Backend.from_vectors(tf_vectors)
    vicinity = Vicinity(items, backend)

    save_path = tmp_path / "bm25_data"
    vicinity.save(save_path)

    loaded = Vicinity.load(save_path)
    assert len(loaded) == 50
    assert loaded.backend.backend_type == Backend.BM25

    query = rng.integers(0, 3, size=(1, 10)).astype(np.float64)
    orig_results = vicinity.query(query, k=5)
    loaded_results = loaded.query(query, k=5)
    assert len(orig_results[0]) == len(loaded_results[0])


def test_bm25_backend_insert_delete() -> None:
    """Test BM25Backend insert and delete."""
    rng = np.random.default_rng(42)
    tf_vectors = rng.integers(0, 5, size=(50, 10)).astype(np.float64)
    items = [f"doc{i}" for i in range(50)]
    backend = BM25Backend.from_vectors(tf_vectors)
    vicinity = Vicinity(items, backend)

    new_tf = rng.integers(0, 5, size=(1, 10)).astype(np.float64)
    vicinity.insert(["doc_new"], new_tf)
    assert len(vicinity) == 51

    vicinity.delete(["doc0"])
    assert len(vicinity) == 50
    assert "doc0" not in vicinity.items


def test_bm25_evaluate() -> None:
    """Test evaluate with BM25 backend."""
    rng = np.random.default_rng(42)
    tf_vectors = rng.integers(0, 5, size=(100, 20)).astype(np.float64)
    items = [f"doc{i}" for i in range(100)]
    vicinity = Vicinity.from_vectors_and_items(tf_vectors, items, backend_type=Backend.BM25)
    query_vectors = tf_vectors[:5]
    qps, recall = vicinity.evaluate(tf_vectors, query_vectors, k=10)
    assert qps > 0
    assert 0 <= recall <= 1


def test_load_metric_fallback(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Test that loading a file without metric field falls back to COSINE with a log warning."""
    items = [f"item{i}" for i in range(50)]
    vectors = np.random.default_rng(42).random((50, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC)
    save_path = tmp_path / "vicinity_fallback"
    vicinity.save(save_path)

    args_path = save_path / "arguments.json"
    with open(args_path) as f:
        args_data = json.load(f)
    del args_data["metric"]
    with open(args_path, "w") as f:
        json.dump(args_data, f)

    with caplog.at_level(logging.WARNING):
        loaded = Vicinity.load(save_path)
    assert loaded.metric.value == "cosine"
    assert any("metric field missing" in rec.message for rec in caplog.records)


def test_consistency_error_on_push(tmp_path: Path) -> None:
    """Test that push_to_hub raises ConsistencyError when vector/item counts mismatch."""
    items = [f"item{i}" for i in range(50)]
    vectors = np.random.default_rng(42).random((50, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC, store_vectors=True)

    vicinity.items.append("extra_item")
    with pytest.raises(ConsistencyError, match="Consistency check failed"):
        vicinity.push_to_hub("test/repo")


def test_delete_duplicate_items() -> None:
    """Test that deleting a value present multiple times in items removes all matching indices."""
    items = ["a", "b", "a", "c", "a"]
    vectors = np.random.default_rng(42).random((5, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC)

    vicinity.delete(["a", "a"])
    assert len(vicinity) == 3
    assert vicinity.items == ["b", "c", "a"]
    assert len(vicinity.backend) == 3

    results = vicinity.query(vectors[1], k=3)
    returned_items = [item for item, _ in results[0]]
    assert "a" in returned_items
    assert "b" in returned_items
    assert "c" in returned_items


def test_delete_all_duplicates_of_same_value() -> None:
    """Test that deleting all occurrences of a duplicate item works correctly."""
    items = ["x", "x", "x"]
    vectors = np.random.default_rng(42).random((3, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC)

    vicinity.delete(["x", "x", "x"])
    assert len(vicinity) == 0
    assert vicinity.items == []


def test_vector_store_length_mismatch() -> None:
    """Test that Vicinity.__init__ raises ValueError when vector_store length differs from items."""
    items = [f"item{i}" for i in range(5)]
    vectors = np.random.default_rng(42).random((5, 8))
    wrong_vectors = np.random.default_rng(42).random((3, 8))
    backend = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC).backend

    from vicinity.backends.basic import BasicVectorStore

    bad_store = BasicVectorStore(vectors=wrong_vectors)
    with pytest.raises(ValueError, match="vector store and list of items are not the same length"):
        Vicinity(items, backend, vector_store=bad_store)


def test_hybrid_scoring_direction() -> None:
    """Test that hybrid scoring ranks items correctly: higher combined score = better rank."""
    items = [f"doc{i}" for i in range(10)]
    vectors = np.random.default_rng(42).random((10, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC, store_vectors=True)

    sparse_results = [[("doc0", 10.0), ("doc5", 0.1)]]
    results = vicinity.query_hybrid(
        vectors=vectors[0], sparse_results=sparse_results, dense_weight=1.0, sparse_weight=1.0, k=10
    )
    assert len(results) == 1

    doc0_result = next(r for r in results[0] if r.item == "doc0")
    doc5_result = next(r for r in results[0] if r.item == "doc5")
    assert doc0_result.sparse_score == 10.0
    assert doc5_result.sparse_score == 0.1
    assert doc0_result.score > doc5_result.score


def test_hybrid_dense_only_score_is_similarity() -> None:
    """Test that dense-only hybrid results have score = 1 - distance (higher is better)."""
    items = [f"item{i}" for i in range(10)]
    vectors = np.random.default_rng(42).random((10, 8))
    vicinity = Vicinity.from_vectors_and_items(vectors, items, backend_type=Backend.BASIC, store_vectors=True)

    results = vicinity.query_hybrid(vectors=vectors[0], k=3)
    assert len(results) == 1
    first = results[0][0]
    assert first.dense_score is not None
    assert first.sparse_score is None
    assert abs(first.score - (1.0 - first.dense_score)) < 1e-9
    assert first.score > 0
