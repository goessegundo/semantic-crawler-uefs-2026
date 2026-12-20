"""
Testes de checkpoint/resume e graceful shutdown — coleta massiva.
"""

from __future__ import annotations

from focused_crawler import checkpoint
from focused_crawler.discovery import ProvenanceStore, LinkRecord


def test_save_load_roundtrip(tmp_path):
    state = {
        "processed": 42,
        "queue": [["http://a", 0, 0], ["http://b", 1, 0]],
        "visited": ["http://a", "http://b"],
        "counters": {"downloads_succeeded": 10},
    }
    path = tmp_path / "ckpt.json"
    checkpoint.save_checkpoint(path, state)
    assert checkpoint.checkpoint_exists(path)
    loaded = checkpoint.load_checkpoint(path)
    assert loaded == state


def test_provenance_store_serialization(tmp_path):
    store = ProvenanceStore()
    store.add_seed("http://s/seed", "âncora")
    store.add_link(LinkRecord(
        target_url="http://s/t", source_url="http://s/seed", source_title="T",
        source_depth=0, target_depth=1, anchor_text="anc", surrounding_text="ctx"),
        ["http://s/seed"])

    d = store.to_dict()
    checkpoint.save_checkpoint(tmp_path / "prov.json", d)
    loaded = checkpoint.load_checkpoint(tmp_path / "prov.json")

    restored = ProvenanceStore.from_dict(loaded)
    ctx = restored.context_for("http://s/t", 1)
    assert ctx.discovery_count == 1
    assert "http://s/seed" in ctx.seed_origins
    assert ctx.anchor_text() == "anc"


def test_graceful_shutdown_flag():
    checkpoint.reset_shutdown()
    assert checkpoint.shutdown_requested() is False
    checkpoint.request_shutdown()
    assert checkpoint.shutdown_requested() is True
    checkpoint.reset_shutdown()
    assert checkpoint.shutdown_requested() is False
