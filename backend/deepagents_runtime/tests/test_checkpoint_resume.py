"""The checkpoint of a run: how it is kept, and what a run does with one that it finds."""

from __future__ import annotations

import asyncio
import os
import pickle
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fake_agent import Checkpointer, FakeAgent, Published, answer, run_job_with
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict
from ultra_deepagents.checkpointing import (
    CheckpointRunState,
    CheckpointStateUnavailableError,
    DurableCheckpointer,
    InMemoryCheckpointStateStore,
    PostgresCheckpointStateStore,
    _decode_thread_slice,
    _encode_thread_slice,
    checkpoint_run_state,
    run_graph_config,
)
from ultra_deepagents.run.errors import CheckpointReconciliationPendingError
from ultra_deepagents.run.events import RunEventSequencer


class _State(TypedDict):
    steps: list


def _build_crashing_graph(side_effects: list[str], crash_armed: dict[str, bool]):
    """A 3-node graph whose middle node crashes once, recording every node
    execution so a test can prove completed nodes are not re-run on resume."""

    def node_a(state: _State) -> _State:
        side_effects.append("A")
        return {"steps": [*state.get("steps", []), "A"]}

    def node_b(state: _State) -> _State:
        side_effects.append("B")
        if crash_armed["v"]:
            crash_armed["v"] = False
            raise RuntimeError("simulated worker kill mid-run")
        return {"steps": state["steps"] + ["B"]}

    def node_c(state: _State) -> _State:
        side_effects.append("C")
        return {"steps": state["steps"] + ["C"]}

    graph = StateGraph(_State)
    graph.add_node("a", node_a)
    graph.add_node("b", node_b)
    graph.add_node("c", node_c)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")
    graph.add_edge("c", END)
    return graph


def test_durable_checkpointer_resumes_across_process_restart_without_repeating_completed_nodes():
    # One shared store models the durable Postgres backend; two checkpointer
    # instances model two worker processes (the second has empty memory).
    store = InMemoryCheckpointStateStore()
    side_effects: list[str] = []
    crash_armed = {"v": True}
    run_id = "run_resume_1"
    config = run_graph_config(run_id, recursion_limit=50)

    async def scenario() -> dict:
        # Process 1: run until the middle node crashes.
        saver1 = DurableCheckpointer(store)
        app1 = _build_crashing_graph(side_effects, crash_armed).compile(checkpointer=saver1)
        crashed = False
        try:
            await app1.ainvoke({"steps": []}, config)
        except RuntimeError:
            crashed = True
        # Persistence is debounced; in a real run the sub-second window elapses
        # between super-steps, so the completed node's checkpoint is durable
        # before a crash. Force the trailing persist to model that.
        await saver1.flush()

        # Process 2: fresh memory; hydrate durable state, then resume with None.
        saver2 = DurableCheckpointer(store)
        hydrated = await saver2.hydrate(run_id)
        app2 = _build_crashing_graph(side_effects, crash_armed).compile(checkpointer=saver2)
        result = await app2.ainvoke(None, config)
        return {"crashed": crashed, "hydrated": hydrated, "result": result}

    outcome = asyncio.run(scenario())

    assert outcome["crashed"] is True
    assert outcome["hydrated"] is True, "second process must restore durable checkpoint state"
    assert outcome["result"]["steps"] == ["A", "B", "C"]
    # The completed node A ran exactly once across both processes — its work was
    # not wasted on restart. Only the in-flight node B re-ran (once per process).
    assert side_effects.count("A") == 1
    assert side_effects.count("B") == 2
    assert side_effects.count("C") == 1


def test_durable_checkpointer_reports_no_pending_work_for_unknown_run():
    store = InMemoryCheckpointStateStore()
    saver = DurableCheckpointer(store)

    async def scenario() -> bool:
        return await saver.hydrate("run_never_seen")

    assert asyncio.run(scenario()) is False


def test_checkpoint_run_state_distinguishes_absent_pending_and_completed():
    config = run_graph_config("run-state", recursion_limit=50)

    def state_of(agent: Any, *, hydrated: bool) -> CheckpointRunState:
        return asyncio.run(checkpoint_run_state(agent, config, hydrated=hydrated))

    # Without a checkpoint nobody asks the agent: this one could not answer.
    assert state_of(object(), hydrated=False) is CheckpointRunState.ABSENT
    assert state_of(FakeAgent(pending=("tools",)), hydrated=True) is CheckpointRunState.PENDING
    assert state_of(FakeAgent(), hydrated=True) is CheckpointRunState.COMPLETED


@pytest.mark.parametrize("row", [ConnectionError("the database is away"), b"not a checkpoint"])
def test_a_checkpoint_that_cannot_be_read_does_not_count_as_none(row: Exception | bytes):
    """Without one a run starts anew, and does all of its work again."""
    store = InMemoryCheckpointStateStore()
    store.load = AsyncMock(side_effect=[row])

    with pytest.raises(CheckpointStateUnavailableError):
        asyncio.run(DurableCheckpointer(store).hydrate("run-1"))


def test_a_restored_state_that_cannot_be_read_does_not_count_as_none():
    agent = SimpleNamespace(aget_state=AsyncMock(side_effect=ConnectionError("away")))

    with pytest.raises(CheckpointStateUnavailableError):
        asyncio.run(checkpoint_run_state(agent, {}, hydrated=True))


def test_durable_checkpointer_clear_thread_removes_only_runtime_state_and_preserves_durable_store():
    store = InMemoryCheckpointStateStore()
    saver = DurableCheckpointer(store)
    config_a = run_graph_config("run-clear-a", recursion_limit=50)
    config_b = run_graph_config("run-clear-b", recursion_limit=50)

    def has_runtime_state(thread_id: str) -> bool:
        return (
            bool(saver.storage.get(thread_id))
            or any(key[0] == thread_id for key in saver.blobs)
            or any(key[0] == thread_id for key in saver.writes)
        )

    async def scenario() -> dict:
        graph = _build_crashing_graph([], {"v": False})
        app = graph.compile(checkpointer=saver)
        await app.ainvoke({"steps": []}, config_a)
        await app.ainvoke({"steps": []}, config_b)
        await saver.flush()  # debounced persists land before we inspect durable state
        before = {
            "a_runtime": has_runtime_state("run-clear-a"),
            "b_runtime": has_runtime_state("run-clear-b"),
            "a_durable": await store.load("run-clear-a"),
            "b_durable": await store.load("run-clear-b"),
        }

        saver.clear_thread("run-clear-a")
        after_clear = {
            "a_runtime": has_runtime_state("run-clear-a"),
            "b_runtime": has_runtime_state("run-clear-b"),
            "a_durable": await store.load("run-clear-a"),
            "b_durable": await store.load("run-clear-b"),
        }
        rehydrated = await saver.hydrate("run-clear-a")
        return {
            "before": before,
            "after_clear": after_clear,
            "rehydrated": rehydrated,
            "a_runtime_after_hydrate": has_runtime_state("run-clear-a"),
        }

    outcome = asyncio.run(scenario())

    assert outcome["before"]["a_runtime"] is True
    assert outcome["before"]["b_runtime"] is True
    assert outcome["before"]["a_durable"]
    assert outcome["before"]["b_durable"]
    assert outcome["after_clear"]["a_runtime"] is False
    assert outcome["after_clear"]["b_runtime"] is True
    assert outcome["after_clear"]["a_durable"] == outcome["before"]["a_durable"]
    assert outcome["after_clear"]["b_durable"] == outcome["before"]["b_durable"]
    assert outcome["rehydrated"] is True
    assert outcome["a_runtime_after_hydrate"] is True


def test_run_graph_config_scopes_checkpoints_to_the_run():
    config = run_graph_config("run_xyz", recursion_limit=1000)
    assert config["recursion_limit"] == 1000
    assert config["configurable"]["thread_id"] == "run_xyz"
    assert config["configurable"]["checkpoint_ns"] == ""


def test_checkpoint_thread_slice_is_compressed_and_backward_compatible():
    large_message = "deterministic checkpoint payload " * 10000
    slice_ = {
        "storage": {
            "": {
                "checkpoint-1": {
                    "channel_values": {
                        "messages": [{"role": "assistant", "content": large_message}]
                    }
                }
            }
        },
        "blobs": {},
        "writes": {},
    }
    legacy_blob = pickle.dumps({"version": 1, "slice": slice_}, protocol=pickle.HIGHEST_PROTOCOL)

    encoded = _encode_thread_slice(slice_)

    assert encoded.startswith(b"ULTRA_DEEPAGENTS_CKPT")
    assert len(encoded) < len(legacy_blob) * 0.35
    assert _decode_thread_slice(encoded) == slice_
    assert _decode_thread_slice(legacy_blob) == slice_


class Database:
    """A connection to PostgreSQL that keeps its statements. Each one finds ``row``."""

    def __init__(self, *row: bool, rowcount: int = 0) -> None:
        self.statements: list[tuple[str, tuple | None]] = []
        self._found = SimpleNamespace(rowcount=rowcount, fetchone=AsyncMock(return_value=row))

    async def execute(self, sql: str, params: tuple | None = None) -> SimpleNamespace:
        self.statements.append((sql, params))
        return self._found

    @property
    def text(self) -> str:
        return "\n".join(sql for sql, _params in self.statements)


def _store(database: Database, *, ready: bool = True) -> PostgresCheckpointStateStore:
    store = PostgresCheckpointStateStore("postgresql://unused")
    store._connection = AsyncMock(return_value=database)
    store._ready = ready
    return store


def test_postgres_checkpoint_store_schema_indexes_updated_at_for_gc():
    database = Database(False, False)

    asyncio.run(_store(database, ready=False).ensure_schema())

    assert "CREATE TABLE IF NOT EXISTS deepagents_checkpoint_threads" in database.text
    assert "REFERENCES control_runs(run_id) ON DELETE CASCADE" in database.text
    assert (
        "CREATE INDEX IF NOT EXISTS deepagents_checkpoint_threads_updated_at_idx" in database.text
    )
    assert "ON deepagents_checkpoint_threads (updated_at)" in database.text


def test_postgres_checkpoint_store_skips_index_ddl_when_catalog_definition_is_current():
    database = Database(True, True)

    asyncio.run(_store(database, ready=False).ensure_schema())

    [catalog_query] = [
        sql
        for sql, _params in database.statements
        if "FROM pg_catalog.pg_class AS index_relation" in sql
    ]
    assert "index_info.indislive" in catalog_query
    assert "CREATE INDEX IF NOT EXISTS" not in database.text


def test_postgres_checkpoint_gc_preserves_nonterminal_resume_state():
    database = Database(rowcount=2)

    assert asyncio.run(_store(database).delete_older_than(72 * 3600)) == 2

    sql, params = database.statements[-1]
    assert "USING control_runs AS control_run" in sql
    assert "checkpoint_row.thread_id = control_run.run_id" in sql
    assert "control_run.status IN ('succeeded', 'failed', 'canceled')" in sql
    assert "queued" not in sql
    assert "running" not in sql
    assert "waiting_for_input" not in sql
    assert params == (float(72 * 3600),)


def test_postgres_checkpoint_store_skips_identical_state_rewrites():
    database = Database()

    asyncio.run(_store(database).save("run-1", b"state"))

    assert "ON CONFLICT (thread_id)" in database.text
    assert "state IS DISTINCT FROM EXCLUDED.state" in database.text


def test_run_job_resumes_with_none_payload_and_seeded_sequencer_when_checkpoint_pending():
    """run_job must drive a redelivered run into LangGraph resume: invoke with
    a None payload (continue from checkpoint) and seed event ids above the
    run's already-persisted events so resumed events are not deduped away."""
    agent = FakeAgent([answer("resumed answer")], pending=("tools",))
    built_with: dict[str, Any] = {}

    def agent_factory(_settings, **kwargs):
        built_with.update(kwargs)
        return agent

    events = Published()
    events_when_ready: list[int] = []
    checkpointer = Checkpointer(found=True)

    run_job_with(
        agent_factory,
        events,
        "resume me",
        checkpointer=checkpointer,
        sequencer=RunEventSequencer("run-1", start=42),
        on_event_emission_ready=lambda: events_when_ready.append(len(events)),
    )

    # run_job must hydrate the run's durable checkpoint before checking pending
    # work, or a restarted worker always sees empty state and restarts the run.
    assert ("hydrate", "run-1") in checkpointer.calls
    # Resume payload is None (continue from checkpoint), not the original messages.
    [call] = agent.calls
    assert call.payload is None
    assert call.config["configurable"]["thread_id"] == "run-1"
    assert built_with["checkpointer"] is checkpointer
    assert events_when_ready == [0]
    # The first stamped event sits above the seeded floor so it cannot collide
    # with the original partial run's persisted event ids.
    assert min(event["sequence"] for event in events) > 42
    assert "run.resumed" in events.kinds


def test_run_job_starts_fresh_when_no_checkpoint_pending():
    agent = FakeAgent([answer("fresh")])
    events = Published()
    events_when_ready: list[int] = []

    run_job_with(
        agent,
        events,
        "hello",
        checkpointer=DurableCheckpointer(InMemoryCheckpointStateStore()),
        on_event_emission_ready=lambda: events_when_ready.append(len(events)),
    )

    assert agent.calls[0].payload == {"messages": [{"role": "user", "content": "hello"}]}
    assert events_when_ready == [0]


def test_run_job_completed_checkpoint_waits_without_publishing_or_recomputing():
    agent = FakeAgent()
    events = Published()
    events_when_ready: list[int] = []
    checkpointer = Checkpointer(found=True)

    with pytest.raises(CheckpointReconciliationPendingError):
        run_job_with(
            agent,
            events,
            "do not replay",
            checkpointer=checkpointer,
            sequencer=RunEventSequencer("run-1", start=41),
            on_event_emission_ready=lambda: events_when_ready.append(len(events)),
        )

    assert checkpointer.calls == [("hydrate", "run-1")]
    assert agent.calls == []
    assert events == []
    assert events_when_ready == []


_POSTGRES_DSN = os.getenv(
    "ULTRA_CHECKPOINT_TEST_DSN",
    os.getenv("ULTRA_CONTROL_TEST_DATABASE_URL", ""),
)


@pytest.mark.skipif(not _POSTGRES_DSN, reason="no Postgres DSN configured for checkpoint test")
def test_postgres_checkpoint_store_round_trips_durable_resume():
    side_effects: list[str] = []
    crash_armed = {"v": True}
    suffix = uuid.uuid4().hex
    thread_id = f"thread_pg_resume_{suffix}"
    run_id = f"run_pg_resume_{suffix}"
    config = run_graph_config(run_id, recursion_limit=50)

    async def scenario() -> dict:
        store1 = PostgresCheckpointStateStore(_POSTGRES_DSN)
        try:
            await store1.ensure_schema()
            conn = await store1._connection()
            await conn.execute(
                """
                INSERT INTO control_threads (
                  thread_id, user_id, title, status, created_at, updated_at, metadata
                ) VALUES (%s, %s, %s, 'active', now(), now(), '{}'::jsonb)
                """,
                (thread_id, f"user_{suffix}", "Checkpoint resume integration"),
            )
            await conn.execute(
                """
                INSERT INTO control_runs (
                  run_id, thread_id, user_id, goal, status, workflow_kind,
                  created_at, updated_at, metadata
                ) VALUES (%s, %s, %s, %s, 'running', 'deep_agents', now(), now(), '{}'::jsonb)
                """,
                (run_id, thread_id, f"user_{suffix}", "Checkpoint resume integration"),
            )
            saver1 = DurableCheckpointer(store1)
            app1 = _build_crashing_graph(side_effects, crash_armed).compile(checkpointer=saver1)
            crashed = False
            try:
                await app1.ainvoke({"steps": []}, config)
            except RuntimeError:
                crashed = True
            assert await saver1.flush(run_id) is True
            await store1.close()

            # Brand-new store + saver: only Postgres carries the state across.
            store2 = PostgresCheckpointStateStore(_POSTGRES_DSN)
            saver2 = DurableCheckpointer(store2)
            try:
                hydrated = await saver2.hydrate(run_id)
                app2 = _build_crashing_graph(side_effects, crash_armed).compile(checkpointer=saver2)
                result = await app2.ainvoke(None, config)
                await saver2.adelete_thread(run_id)
                return {"crashed": crashed, "hydrated": hydrated, "result": result}
            finally:
                await store2.close()
        finally:
            if not store1._conn or store1._conn.closed:
                cleanup = PostgresCheckpointStateStore(_POSTGRES_DSN)
            else:
                cleanup = store1
            try:
                cleanup_conn = await cleanup._connection()
                await cleanup_conn.execute(
                    "DELETE FROM control_threads WHERE thread_id = %s", (thread_id,)
                )
            finally:
                await cleanup.close()

    outcome = asyncio.run(scenario())
    assert outcome["crashed"] is True
    assert outcome["hydrated"] is True
    assert outcome["result"]["steps"] == ["A", "B", "C"]
    assert side_effects.count("A") == 1
    assert side_effects.count("C") == 1


def test_durable_checkpointer_adelete_thread_removes_runtime_and_durable_row():
    store = InMemoryCheckpointStateStore()
    saver = DurableCheckpointer(store, persist_debounce_seconds=0.0)
    config = run_graph_config("run-del", recursion_limit=50)

    async def scenario() -> dict:
        app = _build_crashing_graph([], {"v": False}).compile(checkpointer=saver)
        await app.ainvoke({"steps": []}, config)
        await saver.flush()
        durable_before = await store.load("run-del")
        await saver.adelete_thread("run-del")
        return {
            "durable_before": durable_before,
            "durable_after": await store.load("run-del"),
            "runtime_after": bool(saver.storage.get("run-del")),
            "task_after": "run-del" in saver._persist_tasks,
            "dirty_after": "run-del" in saver._dirty,
        }

    outcome = asyncio.run(scenario())
    assert outcome["durable_before"] is not None  # was durably checkpointed
    assert outcome["durable_after"] is None  # terminal delete removed the row
    assert outcome["runtime_after"] is False  # in-memory slice cleared
    assert outcome["task_after"] is False
    assert outcome["dirty_after"] is False


def test_durable_checkpointer_adelete_thread_cancels_pending_persist_no_resurrection():
    # A long debounce means the scheduled persist is still pending when we delete;
    # adelete_thread must cancel it so a late write can't recreate the row.
    store = InMemoryCheckpointStateStore()
    saver = DurableCheckpointer(store, persist_debounce_seconds=5.0)
    config = run_graph_config("run-race", recursion_limit=50)

    async def scenario() -> bytes | None:
        app = _build_crashing_graph([], {"v": False}).compile(checkpointer=saver)
        await app.ainvoke({"steps": []}, config)
        assert "run-race" in saver._persist_tasks  # a persist is pending
        await saver.adelete_thread("run-race")
        await asyncio.sleep(0.05)  # give any uncancelled task a chance to fire
        return await store.load("run-race")

    assert asyncio.run(scenario()) is None


def test_durable_checkpointer_flush_reports_failure_until_freshest_state_is_persisted():
    class _FailingStore(InMemoryCheckpointStateStore):
        fail_saves = True

        async def save(self, thread_id: str, blob: bytes) -> None:
            if self.fail_saves:
                raise RuntimeError("simulated durable save failure")
            await super().save(thread_id, blob)

    async def scenario() -> dict:
        store = _FailingStore()
        saver = DurableCheckpointer(store, persist_debounce_seconds=5.0)
        config = run_graph_config("run-flush-fence", recursion_limit=50)
        app = _build_crashing_graph([], {"v": False}).compile(checkpointer=saver)
        await app.ainvoke({"steps": []}, config)
        first = await saver.flush("run-flush-fence")
        runtime_after_failure = saver._thread_has_runtime_state("run-flush-fence")
        store.fail_saves = False
        second = await saver.flush("run-flush-fence")
        return {
            "first": first,
            "second": second,
            "runtime_after_failure": runtime_after_failure,
            "durable": await store.load("run-flush-fence"),
        }

    outcome = asyncio.run(scenario())

    assert outcome["first"] is False
    assert outcome["runtime_after_failure"] is True
    assert outcome["second"] is True
    assert outcome["durable"] is not None


def test_checkpoint_store_gc_reaps_only_rows_older_than_retention():
    async def scenario() -> dict:
        store = InMemoryCheckpointStateStore()
        await store.save("old", b"x")
        await store.save("fresh", b"y")
        # Deterministic clock: now=1000, old saved at 0, fresh at 900, retention 500.
        store._saved_at["old"] = 0.0
        store._saved_at["fresh"] = 900.0
        reaped = await store.delete_older_than(500, now_seconds=1000.0)
        return {
            "reaped": reaped,
            "old": await store.load("old"),
            "fresh": await store.load("fresh"),
        }

    outcome = asyncio.run(scenario())
    assert outcome["reaped"] == 1
    assert outcome["old"] is None
    assert outcome["fresh"] is not None


def test_durable_checkpointer_gc_wires_through_to_store():
    async def scenario() -> int:
        store = InMemoryCheckpointStateStore()
        await store.save("abandoned", b"x")
        store._saved_at["abandoned"] = store._saved_at["abandoned"] - 10_000
        saver = DurableCheckpointer(store, persist_debounce_seconds=0.0)
        return await saver.gc(retention_seconds=3600)

    assert asyncio.run(scenario()) == 1
