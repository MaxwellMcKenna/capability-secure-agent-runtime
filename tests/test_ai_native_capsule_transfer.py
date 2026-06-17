"""
Tests for CapsuleTransferService.
"""

import json
import os
import tempfile
import uuid

from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport, AgentPortMessage
from agent_environment_lab.ai_native.capsule_transfer import (
    CapsuleTransferRequest,
    CapsuleTransferResult,
    CapsuleTransferService,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore


def _make_store() -> StateCapsuleStore:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    store = StateCapsuleStore(path)
    return store


def _cleanup_store(store: StateCapsuleStore) -> None:
    store.close()
    if os.path.exists(store._db_path):
        os.remove(store._db_path)


def test_export_includes_capsule_and_transfer_metadata():
    store = _make_store()
    try:
        capsule = store.create(owner="alice", title="test capsule")
        capsule_id = capsule.capsule_id
        store.attach_artifact(capsule_id, "note", {"text": "hello"})

        transport = InProcessAgentTransport()
        port = AgentPort(transport=transport)
        port.register_agent("alice", b"secret1")
        port.register_agent("bob", b"secret2")

        service = CapsuleTransferService(store, port)
        request = service.export_for_transfer(capsule_id, "alice", "bob")

        assert request.transfer_id is not None
        assert request.sender_id == "alice"
        assert request.recipient_id == "bob"
        assert request.capsule_id == capsule_id
        assert request.message_type == AgentPortMessage.CAPSULE_TRANSFERRED
        assert request.created_at is not None

        capsule_export = request.capsule_export
        assert capsule_export["capsule_id"] == capsule_id
        assert capsule_export["owner"] == "alice"
        assert capsule_export["title"] == "test capsule"
        assert capsule_export["artifacts"]["note"]["value"]["text"] == "hello"
        assert "events" in capsule_export
    finally:
        _cleanup_store(store)


def test_send_through_in_process_agent_port_receive_and_import():
    store_sender = _make_store()
    store_recipient = _make_store()
    try:
        capsule = store_sender.create(owner="alice", title="shared data")
        capsule_id = capsule.capsule_id
        store_sender.attach_artifact(capsule_id, "config", {"key": "value"})

        transport = InProcessAgentTransport()
        port = AgentPort(transport=transport)
        port.register_agent("alice", b"secret1")
        port.register_agent("bob", b"secret2")

        service = CapsuleTransferService(store_sender, port)
        result = service.send_capsule(capsule_id, "alice", "bob")
        assert result.success is True
        assert result.capsule_id == capsule_id

        # Bob receives
        envelopes = port.receive_verified("bob")
        assert len(envelopes) == 1
        env = envelopes[0]
        assert env.message_type == AgentPortMessage.CAPSULE_TRANSFERRED
        assert env.sender_id == "alice"
        assert env.recipient_id == "bob"

        # Bob imports
        service_recipient = CapsuleTransferService(store_recipient, port)
        imported = service_recipient.receive_capsule(env.payload)
        assert imported.capsule_id == capsule_id
        assert imported.owner == "alice"
        assert imported.title == "shared data"
        assert imported.artifacts["config"]["value"]["key"] == "value"
    finally:
        _cleanup_store(store_sender)
        _cleanup_store(store_recipient)


def test_duplicate_import_without_overwrite_raises():
    store = _make_store()
    try:
        capsule = store.create(owner="alice", title="unique")
        capsule_id = capsule.capsule_id

        # Export
        export = store.export(capsule_id)

        # Import into same store (first time works)
        store.import_capsule(export, overwrite=False)

        # Second import without overwrite should raise
        try:
            store.import_capsule(export, overwrite=False)
            assert False, "Expected ValueError"
        except ValueError:
            pass
    finally:
        _cleanup_store(store)


def test_overwrite_works():
    store = _make_store()
    try:
        capsule = store.create(owner="alice", title="original")
        capsule_id = capsule.capsule_id
        store.attach_artifact(capsule_id, "data", {"version": 1})

        export = store.export(capsule_id)

        # Modify the export to simulate an updated capsule
        export["title"] = "updated"
        export["artifacts"]["data"]["value"]["version"] = 2

        # Overwrite import
        imported = store.import_capsule(export, overwrite=True)
        assert imported.capsule_id == capsule_id
        assert imported.title == "updated"
        assert imported.artifacts["data"]["value"]["version"] == 2
    finally:
        _cleanup_store(store)


def test_receive_capsule_via_service():
    store_sender = _make_store()
    store_recipient = _make_store()
    try:
        capsule = store_sender.create(owner="alice", title="via service")
        capsule_id = capsule.capsule_id
        store_sender.attach_artifact(capsule_id, "msg", {"text": "hello world"})

        transport = InProcessAgentTransport()
        port = AgentPort(transport=transport)
        port.register_agent("alice", b"secret1")
        port.register_agent("bob", b"secret2")

        service_sender = CapsuleTransferService(store_sender, port)
        result = service_sender.send_capsule(capsule_id, "alice", "bob")
        assert result.success is True

        envelopes = port.receive_verified("bob")
        assert len(envelopes) == 1

        service_recipient = CapsuleTransferService(store_recipient, port)
        imported = service_recipient.receive_capsule(envelopes[0].payload)
        assert imported.capsule_id == capsule_id
        assert imported.owner == "alice"
        assert imported.artifacts["msg"]["value"]["text"] == "hello world"
    finally:
        _cleanup_store(store_sender)
        _cleanup_store(store_recipient)
