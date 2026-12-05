"""Durable native-message decisions can be joined to their original web input."""

import hashlib
import json
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

from omnigent.debug_logging import record_to_row
from omnigent.entities.conversation import MessageData, NewConversationItem
from omnigent.runtime import pending_inputs, session_stream
from omnigent.server.routes._sessions.orchestration import (
    _persist_external_conversation_item,
    _record_native_input_lifecycle,
    _settle_undelivered_native_input,
)
from omnigent.server.schemas import SessionEventInput
from omnigent.stores.conversation_store import PENDING_INPUT_RESPONSE_ID
from omnigent.stores.conversation_store.sqlalchemy_store import SqlAlchemyConversationStore


@pytest.mark.asyncio
async def test_rejected_durable_input_restores_by_client_id_after_server_restart(
    db_uri: str,
) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(title="Test", labels={"omnigent.wrapper": "codex-native"})
    content = [{"type": "input_text", "text": "saved message"}]
    stable_id = "a" * 32
    store.append(
        conv.id,
        [
            NewConversationItem(
                type="message",
                response_id=PENDING_INPUT_RESPONSE_ID,
                data=MessageData(role="user", content=content, user_authored=True),
                stable_id=stable_id,
                status="incomplete",
                created_by="alice@example.com",
            )
        ],
    )
    original_pending = pending_inputs.record(conv.id, content, stable_id=stable_id)
    original = pending_inputs.delivery_attributes_for(conv.id, original_pending)
    pending_inputs.reset_for_tests()
    newer = pending_inputs.record(conv.id, [{"type": "input_text", "text": "later message"}])

    for _ in range(2):
        await _settle_undelivered_native_input(
            store,
            conv.id,
            "resp_rejected",
            stable_id,
            pending_id=original_pending,
            delivery_attempt_id=str(original["delivery_attempt_id"]),
        )

    [saved] = store.list_items(conv.id).data
    assert saved.id == stable_id
    assert saved.response_id == "resp_rejected"
    assert saved.data.content == content
    assert saved.created_by == "alice@example.com"
    assert store.list_pending_inputs(conv.id) == []
    assert [entry["pending_id"] for entry in pending_inputs.snapshot_for(conv.id)] == [newer]
    pending_inputs.resolve(conv.id, newer)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_append", [False, True])
async def test_skipped_message_logs_committed_ids_once_and_keeps_enqueue_identity(
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failed_append: bool,
) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(title="Test", labels={"omnigent.wrapper": "claude-native-ui"})
    private = "private text from the missing message"
    first = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": private}],
        stable_id="a" * 32,
        background_titles_enabled=False,
    )
    pending_inputs.mark_delivery_stage(conv.id, first, "forward_accepted")
    before = pending_inputs.delivery_attributes_for(conv.id, first)
    second = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": "later message"}],
        stable_id="b" * 32,
        background_titles_enabled=False,
    )
    body = SessionEventInput(
        type="external_conversation_item",
        data={
            "item_type": "message",
            "item_data": {
                "role": "user",
                "content": [{"type": "input_text", "text": "later message"}],
            },
            "response_id": "resp_native",
            "source_id": "native:later-record:0",
        },
    )
    published = Mock()
    monkeypatch.setattr(session_stream, "publish", published)
    caplog.set_level(logging.INFO)
    original_append = store.append
    if failed_append:
        monkeypatch.setattr(store, "append", Mock(side_effect=RuntimeError("store unavailable")))
        with pytest.raises(RuntimeError, match="store unavailable"):
            await _persist_external_conversation_item(conv.id, conv, body, store)
        assert not [
            r for r in caplog.records if getattr(r, "event_name", None) == "native_input_settled"
        ]
        assert [p["pending_id"] for p in pending_inputs.snapshot_for(conv.id)] == [first, second]
        monkeypatch.setattr(store, "append", original_append)

    matched_id = await _persist_external_conversation_item(conv.id, conv, body, store)
    rows = [
        record_to_row(r, "server")
        for r in caplog.records
        if getattr(r, "event_name", None) == "native_input_settled"
    ]
    assert len(rows) == 2
    lost, matched = [row["attributes"] for row in rows]
    saved = {item.id: item for item in store.list_items(conv.id).data}
    assert lost["outcome"] == "skipped_without_native_record"
    assert lost["pending_id"] == first
    assert lost["input_stable_id"] == "a" * 32
    assert lost["delivery_attempt_id"] == before["delivery_attempt_id"]
    assert lost["input_enqueued_at_ms"] == str(before["input_enqueued_at_ms"])
    assert lost["last_delivery_stage"] == "forward_accepted"
    assert lost["cause_class"] == "unknown"
    assert lost["reason_code"] == "no_identity_linked_lifecycle"
    assert int(lost["pending_age_ms"]) >= 0
    assert saved[lost["error_item_id"]].data.code == "native_prompt_not_recorded"
    assert saved[lost["error_item_id"]].response_id == lost["response_id"]
    assert lost["matched_item_id"] == matched_id
    assert lost["matched_response_id"] == saved[matched_id].response_id == "resp_native"
    assert lost["matched_pending_id"] == second
    assert lost["match_method"] == "normalized_text"
    assert matched["pending_id"] == second
    assert matched["input_stable_id"] == "b" * 32
    assert matched["outcome"] == "native_transcript_matched"
    assert matched["item_id"] == matched_id
    assert private not in json.dumps(rows)
    receipts = [
        session_stream._sse_safe_attributes(call.args[1]) for call in published.call_args_list
    ]
    assert {
        r["item_id"]: r["cleared_pending_id"] for r in receipts if "cleared_pending_id" in r
    } == {
        lost["item_id"]: first,
        matched_id: second,
    }
    assert any(
        r.get("item_id") == lost["error_item_id"] and r.get("response_id") == lost["response_id"]
        for r in receipts
    )

    newer = pending_inputs.record(conv.id, [{"type": "input_text", "text": "later message"}])
    assert await _persist_external_conversation_item(conv.id, conv, body, store) == matched_id
    assert (
        len(
            [r for r in caplog.records if getattr(r, "event_name", None) == "native_input_settled"]
        )
        == 2
    )
    assert [p["pending_id"] for p in pending_inputs.snapshot_for(conv.id)] == [newer]
    pending_inputs.resolve(conv.id, newer)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_client_id", [False, True])
@pytest.mark.parametrize(
    ("outcome", "cause_class", "reason_code"),
    [
        ("completed", "accepted_missing_native_record", "completed_without_native_record"),
        ("cancelled", "interrupted_or_lifecycle", "response_cancelled"),
        ("incomplete", "interrupted_or_lifecycle", "response_incomplete"),
    ],
)
async def test_lifecycle_without_a_native_record_has_a_stable_cause_class(
    db_uri: str,
    caplog: pytest.LogCaptureFixture,
    outcome: str,
    cause_class: str,
    reason_code: str,
    with_client_id: bool,
) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(title="Test", labels={"omnigent.wrapper": "codex-native"})
    first = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": "missing"}],
        stable_id="a" * 32 if with_client_id else None,
        background_titles_enabled=False,
    )
    second = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": "later"}],
        stable_id="b" * 32,
        background_titles_enabled=False,
    )
    identity = {
        key: value
        for key, value in pending_inputs.delivery_attributes_for(conv.id, first).items()
        if key in {"pending_id", "delivery_attempt_id", "input_stable_id"}
    }
    _record_native_input_lifecycle(
        conv.id,
        {
            "type": "response.in_progress",
            **identity,
            "response": {"id": "resp_missing"},
        },
    )
    _record_native_input_lifecycle(
        conv.id,
        {
            "type": f"response.{outcome}",
            **identity,
            "response": {"id": "resp_missing"},
        },
    )
    assert pending_inputs.has_pending(conv.id)
    assert [entry["pending_id"] for entry in pending_inputs.snapshot_for(conv.id)] == [
        first,
        second,
    ]
    caplog.set_level(logging.INFO)

    await _persist_external_conversation_item(
        conv.id,
        conv,
        SessionEventInput(
            type="external_conversation_item",
            data={
                "item_type": "message",
                "item_data": {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "later"}],
                },
                "response_id": "resp_later",
                "source_id": "codex:later-record:0",
            },
        ),
        store,
    )

    [record] = [
        record
        for record in caplog.records
        if getattr(record, "event_name", None) == "native_input_settled"
        and record.attributes.get("pending_id") == first
    ]
    assert record.attributes["outcome"] == "skipped_without_native_record"
    assert record.attributes["cause_class"] == cause_class
    assert record.attributes["reason_code"] == reason_code
    assert record.attributes["lifecycle_response_id"] == "resp_missing"
    saved = {item.id: item for item in store.list_items(conv.id).data}
    assert saved[record.attributes["item_id"]].data.content[0]["text"] == "missing"
    assert saved[record.attributes["error_item_id"]].data.code == "native_prompt_not_recorded"


@pytest.mark.parametrize("invalid_key", ["input_stable_id", "pending_id", "delivery_attempt_id"])
def test_malformed_lifecycle_identity_does_not_fall_back_to_another_identifier(
    invalid_key: str,
) -> None:
    session_id = "conv_malformed_lifecycle_identity"
    pending_id = pending_inputs.record(session_id, [], stable_id="a" * 32)
    original = pending_inputs.delivery_attributes_for(session_id, pending_id)
    try:
        _record_native_input_lifecycle(
            session_id,
            {**original, "type": "response.completed", invalid_key: "invalid identity"},
        )
        assert (
            pending_inputs.delivery_attributes_for(session_id, pending_id)["last_delivery_stage"]
            == "server_queued"
        )
    finally:
        pending_inputs.resolve(session_id, pending_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_uncertain_or_interrupted_input_does_not_report_missing_message(
    db_uri: str, caplog: pytest.LogCaptureFixture, interrupted: bool
) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(title="Test", labels={"omnigent.wrapper": "claude-native-ui"})
    first = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": "original"}],
        stable_id="a" * 32,
        background_titles_enabled=False,
    )
    uncertain = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": "uncertain"}],
        stable_id="b" * 32,
        background_titles_enabled=False,
    )
    last = pending_inputs.record(
        conv.id,
        [{"type": "input_text", "text": "last"}],
        stable_id="c" * 32,
        background_titles_enabled=False,
    )
    original = pending_inputs.delivery_attributes_for(conv.id, uncertain)
    if interrupted:
        _record_native_input_lifecycle(
            conv.id,
            {"type": "response.cancelled", "input_stable_id": "b" * 32},
        )
        pending_inputs.mark_interrupted(conv.id, [uncertain])
    caplog.set_level(logging.INFO)
    await _persist_external_conversation_item(
        conv.id,
        conv,
        SessionEventInput(
            type="external_conversation_item",
            data={
                "item_type": "message",
                "item_data": {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "original" if interrupted else "reformatted",
                        }
                    ],
                },
                "source_id": "native:reformatted:0",
            },
        ),
        store,
    )
    [record] = [
        r for r in caplog.records if getattr(r, "event_name", None) == "native_input_settled"
    ]
    assert record.attributes["outcome"] == (
        "native_transcript_matched" if interrupted else "native_transcript_fifo_attributed"
    )
    assert record.attributes["pending_id"] == first
    assert record.attributes["match_method"] == (
        "normalized_text" if interrupted else "fifo_fallback"
    )
    assert "error_item_id" not in record.attributes
    later_id = await _persist_external_conversation_item(
        conv.id,
        conv,
        SessionEventInput(
            type="external_conversation_item",
            data={
                "item_type": "message",
                "item_data": {"role": "user", "content": [{"type": "input_text", "text": "last"}]},
                "source_id": "native:last:0",
                "response_id": "resp_later",
            },
        ),
        store,
    )
    expected_outcome = "user_interrupted" if interrupted else "prior_fifo_match_uncertain"
    [uncertain_record] = [
        r
        for r in caplog.records
        if getattr(r, "event_name", None) == "native_input_settled"
        and r.attributes["outcome"] == expected_outcome
    ]
    attrs = uncertain_record.attributes
    assert attrs["pending_id"] == uncertain
    assert attrs["input_stable_id"] == "b" * 32
    assert attrs["delivery_attempt_id"] == original["delivery_attempt_id"]
    assert attrs["input_enqueued_at_ms"] == original["input_enqueued_at_ms"]
    assert attrs["matched_item_id"] == later_id
    assert attrs["matched_pending_id"] == last
    assert attrs["matched_response_id"] == "resp_later"
    assert attrs["match_method"] == "normalized_text"
    assert attrs["cause_class"] == (
        "interrupted_or_lifecycle" if interrupted else "reconciliation_ambiguity"
    )
    assert attrs["reason_code"] == (
        "response_cancelled" if interrupted else "prior_fifo_attribution"
    )
    saved = {item.id: item for item in store.list_items(conv.id).data}
    assert len(saved) == 2
    assert saved[later_id].response_id == attrs["matched_response_id"]
    assert all(item.type != "error" for item in saved.values())
    assert "item_id" not in attrs and "error_item_id" not in attrs
    assert pending_inputs.snapshot_for(conv.id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_receipt_expiry_publishes_its_persisted_error_without_failing_a_later_turn(
    db_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    record_property,
    cancelled: bool,
) -> None:
    import asyncio

    from omnigent.entities.conversation import ErrorData
    from omnigent.server import startup_inputs
    from omnigent.server.host_registry import HostRegistry
    from omnigent.server.startup_inputs import ManagedStartupInputs, restore_pending_inputs
    from tests._helpers.polling import poll_until_async

    assert startup_inputs._RECEIPT_TIMEOUT_S == 600.0
    real_asyncio = asyncio
    fire_expiry = asyncio.Event()
    registered_delays: list[float] = []

    class ReceiptClock:
        def __getattr__(self, name):
            return getattr(real_asyncio, name)

        async def sleep(self, delay):
            registered_delays.append(delay)
            await fire_expiry.wait()

    monkeypatch.setattr(startup_inputs, "asyncio", ReceiptClock())
    logger = logging.getLogger("owned-expiry-sse")
    monkeypatch.setattr(logger, "level", logging.INFO)
    monkeypatch.setattr(logger, "propagate", False)
    logger.addHandler(caplog.handler)
    monkeypatch.setattr(session_stream, "sse_logging_enabled", lambda: True)
    monkeypatch.setattr(session_stream, "sse_event_logger", lambda: logger)
    published: list[dict] = []
    original_publish = session_stream.publish

    def observe_publish(session_id, event):
        published.append(event)
        return original_publish(session_id, event)

    monkeypatch.setattr(session_stream, "publish", observe_publish)
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(
        title="Receipt deadline", labels={"omnigent.wrapper": "codex-native"}
    )
    [queued] = store.append(
        conv.id,
        [
            NewConversationItem(
                type="message",
                response_id=PENDING_INPUT_RESPONSE_ID,
                status="in_progress",
                data=MessageData(
                    role="user", content=[{"type": "input_text", "text": "owned receipt"}]
                ),
                stable_id="a" * 32,
            )
        ],
    )
    service = ManagedStartupInputs(store, HostRegistry())
    submissions: list[str] = []

    async def dispatch(context, session_id, event):
        assert await context.claim(store, session_id)
        await restore_pending_inputs(store, session_id)
        pending = pending_inputs.pending_id_for_stable_id(session_id, queued.id)
        assert pending is not None
        submissions.append(queued.id)
        return {"queued": True, "pending_id": pending}

    service.dispatch = dispatch
    from omnigent.server.routes._sessions.helpers import (
        _publish_status,
        _session_active_response_cache,
        _session_status_cache,
    )

    _publish_status(conv.id, "running", response_id="codex_later_turn", persist_live_status=False)
    stream = session_stream.subscribe(conv.id)
    next_event = asyncio.create_task(anext(stream))
    try:
        await poll_until_async(lambda: session_stream.has_subscribers(conv.id), timeout_s=2)
        await service._deliver_scoped(Mock(), conv.id, queued)
        await poll_until_async(lambda: bool(registered_delays), timeout_s=2)
        assert registered_delays == [600.0]
        if cancelled:
            store.set_labels(conv.id, {startup_inputs.STARTUP_LABEL: "cancelled"})
        watches = list(service._receipt_watches.values())
        assert len(watches) == 1
        fire_expiry.set()
        await asyncio.gather(*watches)
        if not cancelled:
            await service._report_failure(
                conv.id,
                f"unconfirmed_{queued.id}",
                startup_inputs._UNCONFIRMED_INPUT_NOTE,
                publish_status=False,
            )
        errors = [
            item for item in store.list_items(conv.id).data if isinstance(item.data, ErrorData)
        ]
        if cancelled:
            assert errors == []
            assert not [e for e in published if e.get("type") == "response.output_item.done"]
        else:
            [failure] = errors
            assert failure.data.code == "startup_input_failed" and failure.data.level in {
                None,
                "error",
            }
            [frame] = [
                e
                for e in published
                if e.get("type") == "response.output_item.done"
                and e.get("item", {}).get("id") == failure.id
            ]
            assert frame == await asyncio.wait_for(next_event, timeout=2)
            [row] = [
                record_to_row(r, "server")
                for r in caplog.records
                if getattr(r, "event_name", None) == "response.output_item.done"
                and getattr(r, "attributes", {}).get("item_id") == failure.id
            ]
            attrs = row["attributes"]
            assert attrs["item_type"] == "error" and attrs.get("item_level") != "info"
            assert (
                attrs["item_code"] == "startup_input_failed"
                and attrs["item_source"] == "execution"
            )
            record_property(
                "expiry_error_shape",
                json.dumps({"event_name": row["event_name"], "attributes": attrs}),
            )
        assert not [
            e
            for e in published
            if e.get("type") == "session.status" and e.get("status") == "failed"
        ]
        assert _session_status_cache.get(conv.id) == "running"
        assert _session_active_response_cache.get(conv.id) == "codex_later_turn"
        assert submissions == [queued.id]
    finally:
        next_event.cancel()
        await asyncio.gather(next_event, return_exceptions=True)
        await stream.aclose()
        await service.shutdown()
        logger.removeHandler(caplog.handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("followup_count", [2, 3])
async def test_agy_joined_user_input_settles_each_followup(
    db_uri: str, monkeypatch: pytest.MonkeyPatch, followup_count: int, tmp_path: Path
) -> None:
    from omnigent.harnesses.antigravity_native.steps import map_step_to_events
    from omnigent.inner.antigravity_native_executor import _content_to_text

    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(
        title="Test", labels={"omnigent.wrapper": "antigravity-native-ui"}
    )
    contents = [
        [{"type": "input_text", "text": "first\nwith a second line"}],
        [
            {"type": "input_file", "file_id": "file_example", "filename": "example.txt"},
            {"type": "input_text", "text": "second"},
        ],
        [{"type": "input_text", "text": "third"}],
    ][:followup_count]
    ids = [
        pending_inputs.record(conv.id, content, stable_id=f"{i + 1:032x}")
        for i, content in enumerate(contents)
    ]
    later = pending_inputs.record(conv.id, [{"type": "input_text", "text": "unread"}])
    rendered = [_content_to_text(content, tmp_path) for content in contents]
    fingerprints = {
        str(pending_inputs.delivery_attributes_for(conv.id, ids[1])["delivery_attempt_id"]): [
            len(rendered[1]),
            hashlib.sha256(rendered[1].encode()).hexdigest(),
        ]
    }
    published = Mock()
    monkeypatch.setattr(session_stream, "publish", published)

    async def mirror(role: str, text: str, source: str) -> str:
        if role == "user":
            step = {"type": "CORTEX_STEP_TYPE_USER_INPUT", "userInput": {"userResponse": text}}
        else:
            step = {
                "type": "CORTEX_STEP_TYPE_PLANNER_RESPONSE",
                "status": "CORTEX_STEP_STATUS_DONE",
                "plannerResponse": {"response": text},
            }
        [mapped] = map_step_to_events(step, conversation_id="example")
        return await _persist_external_conversation_item(
            conv.id,
            conv,
            SessionEventInput(
                type="external_conversation_item",
                data={
                    **mapped.data,
                    "source_id": f"agy:{source}",
                    "attachment_input_fingerprints": fingerprints,
                },
            ),
            store,
        )

    def pending_ids() -> list[str]:
        return [row["pending_id"] for row in pending_inputs.snapshot_for(conv.id)]

    await mirror("assistant", "Old reply", "old-reply")
    assert pending_ids() == [*ids, later]
    joined = "\n".join(rendered)
    store.append(
        conv.id,
        [
            NewConversationItem(
                type="message",
                response_id=PENDING_INPUT_RESPONSE_ID,
                data=MessageData(role="user", content=content),
                stable_id=f"{index + 1:032x}",
                status="incomplete",
            )
            for index, content in enumerate(contents)
        ],
    )
    first_item = await mirror("user", joined, "joined")
    receipts = [
        call.args[1]["data"]
        for call in published.call_args_list
        if call.args[1]["type"] == "session.input.consumed"
    ]
    assert [receipt["cleared_pending_id"] for receipt in receipts] == ids
    assert pending_ids() == [later]
    assert [receipt["data"]["content"] for receipt in receipts] == contents
    assert len({receipt["item_id"] for receipt in receipts}) == followup_count
    await mirror("assistant", "Reply to the follow-ups", "joined-reply")
    rows = store.list_items(conv.id, order="asc").data
    assert [row.data.role for row in rows] == [
        "assistant",
        *["user"] * followup_count,
        "assistant",
    ]
    assert [row.data.content for row in rows[1:-1]] == contents
    assert store.list_pending_inputs(conv.id) == []
    assert len({row.response_id for row in rows[1:-1]}) == 1
    assert [row.to_api_dict()["native_input_receipt"]["pending_id"] for row in rows[1:-1]] == ids
    repeated = [pending_inputs.record(conv.id, content) for content in contents]
    assert await mirror("user", joined, "joined") == first_item
    assert pending_ids() == [later, *repeated]
    assert len(store.list_items(conv.id).data) == followup_count + 2
    assert (
        sum(call.args[1]["type"] == "session.input.consumed" for call in published.call_args_list)
        == followup_count
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["rollback", "duplicate_anchor", "other_harness", "no_source", "unrelated"]
)
async def test_joined_native_settlement_is_atomic_and_opt_in(
    db_uri: str, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    store = SqlAlchemyConversationStore(db_uri)
    wrapper = "claude-native-ui" if mode == "other_harness" else "antigravity-native-ui"
    conv = store.create_conversation(title="Example", labels={"omnigent.wrapper": wrapper})
    # A prefix skip and both consumed entries must stay held at their original
    # positions even if a local send arrives during a failing append.
    ids = [
        pending_inputs.record(conv.id, [{"type": "input_text", "text": text}])
        for text in ("older", "first", "second", "unread")
    ]
    published = Mock()
    monkeypatch.setattr(session_stream, "publish", published)
    body = SessionEventInput(
        type="external_conversation_item",
        data={
            "item_type": "message",
            "item_data": {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "not first\nsecond" if mode == "unrelated" else "first\nsecond",
                    }
                ],
            },
            **({} if mode == "no_source" else {"source_id": "example:joined"}),
        },
    )
    original_append = store.append
    racing = []

    def race_append(session_id, batch, *, dedupe_anchor=None):
        assert dedupe_anchor is not None and len(batch) == 4
        assert pending_inputs.pending_ids(session_id) == [ids[-1]]
        racing.append(
            pending_inputs.record(session_id, [{"type": "input_text", "text": "racing"}])
        )
        if mode == "rollback":
            raise RuntimeError("append failed")
        original_append(session_id, [batch[2]])
        return original_append(session_id, batch, dedupe_anchor=dedupe_anchor)

    if mode == "rollback":
        monkeypatch.setattr(store, "append", race_append)
        with pytest.raises(RuntimeError, match="append failed"):
            await _persist_external_conversation_item(conv.id, conv, body, store)
        assert pending_inputs.pending_ids(conv.id) == [*ids, *racing]
        assert store.list_items(conv.id).data == []
        published.assert_not_called()
        monkeypatch.setattr(store, "append", original_append)
    elif mode == "duplicate_anchor":
        monkeypatch.setattr(store, "append", race_append)
    await _persist_external_conversation_item(conv.id, conv, body, store)
    receipts = [
        call.args[1]["data"]["cleared_pending_id"]
        for call in published.call_args_list
        if call.args[1]["type"] == "session.input.consumed"
    ]
    if mode == "rollback":
        assert receipts == ids[:3]
        assert pending_inputs.pending_ids(conv.id) == [ids[-1], *racing]
    elif mode == "duplicate_anchor":
        assert pending_inputs.pending_ids(conv.id) == [*ids, *racing]
        assert len(store.list_items(conv.id).data) == 1
        published.assert_not_called()
    else:
        # Deliberately retain the unrelated mirror's legacy single FIFO attribution.
        assert receipts == ids[:1]
        assert pending_inputs.pending_ids(conv.id) == ids[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_mode", "mirror_mode"),
    [
        ("resolved", "exact"),
        ("unresolved", "exact"),
        ("resolved", "changed"),
        ("unresolved", "changed"),
        ("resolved", "unavailable"),
        ("resolved", "wrong_attempt"),
    ],
)
async def test_agy_join_verifies_executor_attachment_payload(
    db_uri: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, file_mode: str, mirror_mode: str
) -> None:
    import httpx

    from omnigent.harnesses.antigravity_native import reader
    from omnigent.harnesses.antigravity_native.bridge import (
        AntigravityNativeBridgeState,
        write_bridge_state,
    )
    from omnigent.inner import antigravity_native_executor
    from omnigent.native.input_diagnostics import input_delivery_scope

    monkeypatch.setenv("OMNIGENT_DATA_DIR", str(tmp_path / "data"))
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(
        title="Example", labels={"omnigent.wrapper": "antigravity-native-ui"}
    )
    first = pending_inputs.record(conv.id, [{"type": "input_text", "text": "first"}])
    attachment = {"type": "input_file", "filename": "expected.txt"}
    caption = [] if mirror_mode == "exact" else [{"type": "input_text", "text": "caption"}]
    file_id = pending_inputs.record(conv.id, [{**attachment, "file_id": "file_example"}, *caption])
    later = pending_inputs.record(conv.id, [{"type": "input_text", "text": "later"}])
    attrs = pending_inputs.delivery_attributes_for(conv.id, file_id)
    if mirror_mode == "wrong_attempt":
        attrs = {**attrs, "delivery_attempt_id": "a" * 32}
    write_bridge_state(
        tmp_path, AntigravityNativeBridgeState(session_id=conv.id, conversation_id="example")
    )
    injected = Mock()
    monkeypatch.setattr(antigravity_native_executor, "inject_user_message_via_tui", injected)
    executor = antigravity_native_executor.AntigravityNativeExecutor(bridge_dir=tmp_path)
    block = {**attachment, "file_id": "file_example"}
    if file_mode == "resolved":
        block = {**attachment, "file_data": "data:text/plain;base64,ZXhhbXBsZQ=="}
    with input_delivery_scope(attrs):
        assert await executor.enqueue_session_message(conv.id, [block, *caption])
    rendered = injected.call_args.kwargs["content"]
    assert "expected.txt" in rendered
    assert rendered.startswith("[Attached: " if file_mode == "resolved" else "[Attachment ")
    if mirror_mode == "changed":
        rendered = rendered.replace("expected.txt", "different.txt")

    async def persist(_client, session_id, event):
        if event.event_type == "external_conversation_item":
            await _persist_external_conversation_item(
                session_id, conv, SessionEventInput(type=event.event_type, data=event.data), store
            )

    monkeypatch.setattr(reader, "_post_event", persist)
    published = Mock()
    monkeypatch.setattr(session_stream, "publish", published)
    async with httpx.AsyncClient() as client:
        await reader._emit_step(
            {
                "type": "CORTEX_STEP_TYPE_USER_INPUT",
                "userInput": {"userResponse": f"first\n{rendered}"},
            },
            client=client,
            session_id=conv.id,
            cascade_id="example",
            turn_active=False,
            bridge_dir=None if mirror_mode == "unavailable" else tmp_path,
        )
    receipts = [
        call.args[1]["data"]["cleared_pending_id"]
        for call in published.call_args_list
        if call.args[1]["type"] == "session.input.consumed"
    ]
    if mirror_mode == "exact":
        assert receipts == [first, file_id]
        assert pending_inputs.pending_ids(conv.id) == [later]
        assert store.list_items(conv.id).data[1].data.content == [
            {**attachment, "file_id": "file_example"}
        ]
    else:
        # A miss preserves the existing single FIFO fallback, not a plural match.
        assert receipts == [first]
        assert pending_inputs.pending_ids(conv.id) == [file_id, later]


@pytest.mark.asyncio
@pytest.mark.parametrize("authored", ["line1\r\nline2", "line1\nli\x1bne2"])
@pytest.mark.parametrize("repeat", [False, True])
async def test_agy_join_uses_pasted_text_and_rejects_equivalent_groups(
    db_uri: str, monkeypatch: pytest.MonkeyPatch, authored: str, repeat: bool
) -> None:
    from omnigent.harnesses.antigravity_native.bridge import _paste_payload_bytes
    from omnigent.harnesses.antigravity_native.steps import map_step_to_events

    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(
        title="Example", labels={"omnigent.wrapper": "antigravity-native-ui"}
    )
    consumed = (authored, "tail")
    unread = ("line1\nline2", "tail") if repeat else ("unread",)
    ids = [
        pending_inputs.record(conv.id, [{"type": "input_text", "text": text}])
        for text in (*consumed, *unread)
    ]
    mirror = "\n".join(
        _paste_payload_bytes(text).decode().replace("\r", "\n") for text in consumed
    )
    assert mirror == "line1\nline2\ntail"
    [mapped] = map_step_to_events(
        {"type": "CORTEX_STEP_TYPE_USER_INPUT", "userInput": {"userResponse": mirror}},
        conversation_id="example",
    )
    published = Mock()
    monkeypatch.setattr(session_stream, "publish", published)
    body = SessionEventInput(
        type=mapped.event_type, data={**mapped.data, "source_id": "agy:joined-control"}
    )
    item_id = await _persist_external_conversation_item(conv.id, conv, body, store)
    assert await _persist_external_conversation_item(conv.id, conv, body, store) == item_id
    receipts = [
        call.args[1]["data"]["cleared_pending_id"]
        for call in published.call_args_list
        if call.args[1]["type"] == "session.input.consumed"
    ]
    # Ambiguity falls back to the unchanged single FIFO receipt, never an
    # undelivered classification or any receipt for the later equivalent pair.
    settled = 1 if repeat else 2
    assert receipts == ids[:settled]
    assert pending_inputs.pending_ids(conv.id) == ids[settled:]
    rows = store.list_items(conv.id).data
    assert len(rows) == settled
    assert all(row.type == "message" for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["singleton", "empty_block", "unverified_file", "excluded_file"]
)
async def test_agy_join_only_settles_a_unique_explainable_span(
    db_uri: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenario: str
) -> None:
    from omnigent.harnesses.antigravity_native.bridge import _paste_payload_bytes
    from omnigent.harnesses.antigravity_native.steps import map_step_to_events
    from omnigent.inner.antigravity_native_executor import _content_to_text
    from omnigent.runtime.harnesses._executor_adapter import _translate_input_to_messages

    def text(*parts: str) -> list[dict[str, str]]:
        return [{"type": "input_text", "text": part} for part in parts]

    file = [{"type": "input_file", "filename": "example.txt"}]
    tail = text("tail")
    if scenario == "singleton":
        consumed, unread = [text("li\x1bne\ntail")], [text("line"), tail]
    elif scenario == "empty_block":
        consumed, unread = [text("one", "", "two"), tail], [text("one\n\ntwo"), tail]
    elif scenario == "unverified_file":
        consumed, unread = (
            [file, tail],
            [text("[Attachment example.txt could not be loaded]"), tail],
        )
    else:
        consumed, unread = [text("line"), tail], [text("unread")]
    # In this control an earlier unverified file cannot explain any span of
    # the observed mirror: it contains no rendered attachment marker.
    skipped = [file] if scenario == "excluded_file" else []

    def render(content: list[dict[str, str]]) -> str:
        [message] = _translate_input_to_messages(
            [{"type": "message", "role": "user", "content": content}]
        )
        return (
            _paste_payload_bytes(_content_to_text(message["content"], tmp_path))
            .decode()
            .replace("\r", "\n")
        )

    mirror = "\n".join(map(render, consumed))
    if not skipped:
        assert mirror == "\n".join(map(render, unread))
    store = SqlAlchemyConversationStore(db_uri)
    conv = store.create_conversation(
        title="Example", labels={"omnigent.wrapper": "antigravity-native-ui"}
    )
    ids = [pending_inputs.record(conv.id, content) for content in [*skipped, *consumed, *unread]]
    [mapped] = map_step_to_events(
        {"type": "CORTEX_STEP_TYPE_USER_INPUT", "userInput": {"userResponse": mirror}},
        conversation_id="example",
    )
    published = Mock()
    monkeypatch.setattr(session_stream, "publish", published)
    body = SessionEventInput(type=mapped.event_type, data={**mapped.data, "source_id": "agy:span"})
    item_id = await _persist_external_conversation_item(conv.id, conv, body, store)
    assert await _persist_external_conversation_item(conv.id, conv, body, store) == item_id
    receipts = [
        call.args[1]["data"]["cleared_pending_id"]
        for call in published.call_args_list
        if call.args[1]["type"] == "session.input.consumed"
    ]
    settled = 3 if skipped else 1
    assert receipts == ids[:settled]
    assert pending_inputs.pending_ids(conv.id) == ids[settled:]
    assert [row.type for row in store.list_items(conv.id).data] == (
        ["message", "error", "message", "message"] if skipped else ["message"]
    )
