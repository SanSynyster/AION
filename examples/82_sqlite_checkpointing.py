"""Demonstrate file-backed SQLite checkpointing and connection reopening."""

import importlib.metadata
import importlib.util
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

EXAMPLE_78 = Path(__file__).with_name("78_checkpointing_fundamentals.py")
SPEC = importlib.util.spec_from_file_location("checkpointing_fundamentals", EXAMPLE_78)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT_78 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT_78)
build_graph = EXPERIMENT_78.build_graph

ACTIVITIES = (
    "Define research question",
    "Retrieve scientific literature",
    "Inspect retrieved evidence",
)
THREAD_ID = "sqlite-research-001"


def config() -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": THREAD_ID}}


def checkpoint_id(snapshot: Any) -> str | None:
    return snapshot.config.get("configurable", {}).get("checkpoint_id")


def main() -> None:
    print("=== Versions and runtime ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"SQLite runtime: {sqlite3.sqlite_version}")
    for package in ("langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite"):
        print(f"{package}: {importlib.metadata.version(package)}")

    with tempfile.TemporaryDirectory(prefix="aion-79a-") as temporary_directory:
        database_path = Path(temporary_directory) / "checkpoints.sqlite"
        print(f"\nTemporary database path: {database_path}")

        print("\n=== A. Initial SQLite execution ===")
        with SqliteSaver.from_conn_string(str(database_path)) as first_saver:
            first_graph = build_graph(first_saver)
            for index, activity in enumerate(ACTIVITIES, start=1):
                state = first_graph.invoke({"activity": activity}, config())
                print(
                    f"Invocation {index}: state={state!r}; "
                    f"history_length={len(state['history'])}; "
                    f"execution_count={state['execution_count']}"
                )
            initial_latest = first_graph.get_state(config())
            initial_state = dict(initial_latest.values)
            initial_id = checkpoint_id(initial_latest)
            print(
                f"Latest before close: id={initial_id}; values={initial_state!r}; "
                f"next={initial_latest.next!r}; metadata={initial_latest.metadata!r}"
            )
            print(
                "Historical snapshots before close: "
                f"{len(list(first_graph.get_state_history(config())))}"
            )

        print(
            f"Database exists after first connection closed: {database_path.exists()}; "
            f"size after close: {database_path.stat().st_size} bytes"
        )

        print("\n=== B. Reopen same database with new saver and graph ===")
        with SqliteSaver.from_conn_string(str(database_path)) as reopened_saver:
            reopened_graph = build_graph(reopened_saver)
            restored = reopened_graph.get_state(config())
            old_history = list(reopened_graph.get_state_history(config()))
            print(
                f"New saver and graph objects: {reopened_saver is not first_saver}; "
                f"{reopened_graph is not first_graph}"
            )
            print(
                f"Restored state={restored.values!r}; checkpoint ID={checkpoint_id(restored)}; "
                f"matches prior ID={checkpoint_id(restored) == initial_id}; "
                f"history snapshots={len(old_history)}; next={restored.next!r}"
            )
            print(
                "Parent checkpoint resolves: "
                f"{bool(restored.parent_config and reopened_graph.get_state(restored.parent_config).values)}"
            )
            before_fourth = next(
                snapshot
                for snapshot in old_history
                if snapshot.values.get("execution_count") == 3
            )
            fourth = reopened_graph.invoke(
                {"activity": "Assess evidence coverage"}, config()
            )
            latest_fourth = reopened_graph.get_state(config())
            print(
                f"Continued state={fourth!r}; new checkpoint={checkpoint_id(latest_fourth)}; "
                f"new ID differs={checkpoint_id(latest_fourth) != initial_id}"
            )
            print(
                f"Historical state before fourth activity="
                f"{reopened_graph.get_state(before_fourth.config).values!r}"
            )
            fourth_id = checkpoint_id(latest_fourth)

        print("\n=== C. Reopen after continuation ===")
        with SqliteSaver.from_conn_string(str(database_path)) as third_saver:
            third_graph = build_graph(third_saver)
            after_reopen = third_graph.get_state(config())
            print(
                f"Restored fourth state={after_reopen.values!r}; "
                f"checkpoint ID preserved={checkpoint_id(after_reopen) == fourth_id}; "
                f"history snapshots={len(list(third_graph.get_state_history(config())))}"
            )
            historical_again = third_graph.get_state(before_fourth.config)
            latest_again = third_graph.get_state(config())
            print(
                f"Historical count={historical_again.values['execution_count']}; "
                f"latest unchanged after inspection="
                f"{checkpoint_id(latest_again) == fourth_id}"
            )

        print("\n=== D. Same thread ID in a separate database ===")
        second_database = Path(temporary_directory) / "independent.sqlite"
        with SqliteSaver.from_conn_string(str(second_database)) as independent_saver:
            independent_graph = build_graph(independent_saver)
            unseen = independent_graph.get_state(config())
            print(
                f"Before invoke: values={unseen.values!r}; "
                f"checkpoint ID={checkpoint_id(unseen)!r}"
            )
            independent = independent_graph.invoke(
                {"activity": "Review storage identity"}, config()
            )
            print(f"Independent database result={independent!r}")
        with SqliteSaver.from_conn_string(str(database_path)) as original_again:
            original_graph = build_graph(original_again)
            print(
                "Original database remains: "
                f"{original_graph.get_state(config()).values!r}"
            )

        print("\n=== E. In-memory comparison ===")
        from langgraph.checkpoint.memory import InMemorySaver

        memory_graph = build_graph(InMemorySaver())
        for activity in ACTIVITIES:
            memory_graph.invoke({"activity": activity}, config())
        print(f"In-memory final state={memory_graph.get_state(config()).values!r}")
        fresh_memory_graph = build_graph(InMemorySaver())
        print(
            f"New in-memory saver before invocation="
            f"{fresh_memory_graph.get_state(config()).values!r}"
        )

        print("\n=== F. Read-only SQLite inspection after saver closure ===")
        with sqlite3.connect(f"file:{database_path}?mode=ro", uri=True) as connection:
            table_names = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            row_counts = {
                name: connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                for name in table_names
            }
            journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        print(f"Tables: {table_names!r}")
        print(f"Row counts: {row_counts!r}")
        print(f"Journal mode: {journal_mode}")
        print(
            f"Database size after saver closure: {database_path.stat().st_size} bytes"
        )
        print(
            "Temporary database files are removed when the temporary directory exits."
        )

    print(
        f"Temporary directory removed after exit: {not database_path.parent.exists()}"
    )
    print("\n=== Summary ===")
    print(
        "SQLite restores a thread across saver and graph instances using the same file."
    )
    print("A separate database or a new in-memory saver has independent state.")
    print(
        "This run reopened connections in one Python process; it did not test process restart."
    )


if __name__ == "__main__":
    main()
