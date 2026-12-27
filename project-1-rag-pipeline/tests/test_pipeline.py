"""Synthetic documents and test doubles at external service boundaries."""
import asyncio
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from src.observability import PipelineMetrics


@pytest.fixture
def services():
    kafka, chroma = MagicMock(), MagicMock()
    modules = {"kafka": kafka, "chromadb": chroma, "chromadb.config": MagicMock()}
    with patch.dict(sys.modules, modules), patch("openai.OpenAI") as client:
        api = importlib.import_module("src.api")
        producer = importlib.import_module("src.producer")
        consumer = importlib.import_module("src.consumer")
        yield SimpleNamespace(api=api, producer=producer.DocumentProducer(),
                              processor=consumer.DocumentProcessor(), client=client.return_value)


def test_directory_to_index(tmp_path, services):
    source = tmp_path / "guide.md"
    source.write_text("Retry the failed batch.")
    invalid = tmp_path / "skip.bin"
    invalid.write_bytes(b"binary")
    producer = services.producer
    assert producer.parse_document(invalid) is None
    producer.process_directory(str(tmp_path))
    producer.producer.send.assert_called_once()
    doc = producer.producer.send.call_args.kwargs["value"]
    assert doc["filename"] == source.name
    assert doc["content"] == source.read_text()
    producer.producer.flush.assert_called_once()
    producer.close()

    processor = services.processor
    vector = SimpleNamespace(chunk_index=0, text=doc["content"], model="test",
                             embedding=[0.5], token_count=4)
    processor.embedder.embed_chunks = MagicMock(return_value=[vector])
    message = SimpleNamespace(value=doc)
    processor.consumer.poll.side_effect = [{0: [message]}, KeyboardInterrupt()]
    processor.start()
    processor.consumer.close.assert_called_once()
    processor.collection.upsert.assert_called_once()
    stored = processor.collection.upsert.call_args.kwargs
    assert stored["ids"] == ["guide.md_0"]
    assert stored["documents"] == [doc["content"]]
    assert stored["metadatas"][0]["source"] == source.name


def test_failed_delivery_and_indexing(services):
    producer = services.producer
    producer.producer.send.return_value.get.side_effect = TimeoutError()
    assert not producer.publish_document({"filename": "test.md"})
    processor = services.processor
    assert not processor.process_message(SimpleNamespace(value={}))
    processor.embedder.embed_chunks = MagicMock(side_effect=RuntimeError("unavailable"))
    assert not processor.process_message(SimpleNamespace(value={"content": "test"}))
    processor.collection.upsert.assert_not_called()


def test_search_and_citations(services):
    api = services.api
    api.collection.name = "documents"
    api.collection.count.return_value = 1
    assert asyncio.run(api.health_check())["collection"] == "documents"
    assert asyncio.run(api.collection_stats())["total_documents"] == 1
    services.client.embeddings.create.return_value.data = [SimpleNamespace(embedding=[0.5])]
    api.collection.query.return_value = {
        "documents": [["retry once"]], "distances": [[0.1]],
        "metadatas": [[{"source": "guide", "chunk_index": 4}]],
    }
    search = asyncio.run(api.semantic_search(api.SearchRequest(query="retry", top_k=1)))
    assert search.total_found == 1 and search.results[0].source == "guide"
    chat = services.client.chat.completions.create
    chat.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="Once [1]"))]
    chat.return_value.usage.total_tokens = 7
    answer = asyncio.run(api.rag_query(api.QueryRequest(question="How often?")))
    assert answer.sources[0].chunk_index == 4
    assert answer.tokens_used == 7
    assert "retry once" in chat.call_args.kwargs["messages"][1]["content"]
    api.collection.query.side_effect = RuntimeError("unavailable")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api.semantic_search(api.SearchRequest(query="retry")))
    assert exc.value.status_code == 500


def test_health_snapshot():
    metrics = PipelineMetrics()
    assert metrics.get_health().alerts == []
    metrics.record_embedding_batch(1, 2, 200, 12000)
    metrics.record_query(24000, 2, 200)
    metrics.update_kafka_lag(1000000)
    metrics.update_chroma_count(2)
    health = metrics.get_health()
    assert health.chroma_doc_count == 2
    assert health.embedding_latency_p99_ms == 12000
    assert any(alert.startswith("KAFKA_LAG") for alert in health.alerts)
    assert "rag_kafka_consumer_lag 1000000" in metrics.export_prometheus()


def test_timers_propagate_errors():
    metrics = PipelineMetrics()
    for timer in (metrics.time_embedding_batch(1, 1, 10), metrics.time_query(1, 10)):
        with pytest.raises(RuntimeError):
            with timer:
                raise RuntimeError("synthetic interruption")
    assert metrics.get_health().error_rate_pct > 0
