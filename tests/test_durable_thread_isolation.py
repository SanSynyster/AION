"""Three-process deterministic integration test for durable thread isolation."""

import json
import subprocess
import sys
from pathlib import Path

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/84_durable_thread_isolation.py"
)
RESULT_PREFIX = "AION79C_RESULT="
THREAD_IDS = {
    "A": "durable-research-001",
    "B": "durable-research-002",
    "C": "durable-research-003",
    "D": "durable-research-004",
}


def test_multiple_threads_restore_continue_and_enumerate_after_restart(tmp_path: Path):
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--temp-parent", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = [
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    ]
    assert len(lines) == 1, completed.stdout
    summary = json.loads(lines[0][len(RESULT_PREFIX) :])
    a, b, c = (summary["processes"][role] for role in "ABC")

    assert all(process["returncode"] == 0 for process in (a, b, c))
    assert [row["global_invocation"] for row in a["invocations"]] == list(range(1, 7))
    assert [row["execution_count"] for row in a["invocations"]] == [1, 1, 2, 1, 2, 3]
    assert {
        thread: a["states"][thread]["values"]["execution_count"] for thread in "ABC"
    } == {
        "A": 3,
        "B": 2,
        "C": 1,
    }
    assert a["thread_d_before"]["values"] == {}
    assert a["thread_d_before"]["checkpoint_id"] is None
    assert b["node_calls_before_continuation"] == 0
    assert b["node_calls"] == 3
    assert b["untouched_after_first"]
    assert b["untouched_after_second"]
    assert b["thread_d_before"]["values"] == {}
    assert {
        thread: b["final_states"][thread]["values"]["execution_count"]
        for thread in "ABCD"
    } == {
        "A": 3,
        "B": 4,
        "C": 1,
        "D": 1,
    }
    assert b["final_states"]["D"]["values"]["history"] == [
        "Investigate football player recruitment metrics"
    ]
    assert c["node_calls"] == 0
    assert c["states"] == b["final_states"]
    assert c["historical_b"]["values"] == a["states"]["B"]["values"]
    assert c["historical_b"]["checkpoint_id"] == a["states"]["B"]["checkpoint_id"]
    assert c["latest_b_id_before_inspection"] == c["latest_b_id_after_inspection"]
    assert (
        c["b_history_count_before_inspection"] == c["b_history_count_after_inspection"]
    )
    assert c["b_history_ids_unchanged"]
    assert c["parent_references"]["all_resolved"]
    assert c["parent_references"]["total"] > 0
    enum = c["enumeration"]
    assert enum["unique_thread_ids"] == sorted(THREAD_IDS.values())
    assert sum(enum["per_thread_counts"].values()) == enum["record_count"]
    assert enum["ordering_descending_by_checkpoint_id"]
    assert all(
        c["histories"][thread]["thread_ids"] == [THREAD_IDS[thread]]
        for thread in "ABCD"
    )
    assert c["secondary_database"]["before"]["values"] == {}
    assert c["secondary_database"]["result"]["history"] == [
        "Review independent database storage"
    ]
    assert c["secondary_database"]["original_states_unchanged"]
    assert summary["comparisons"]["A_histories_restored_by_B"]
    assert summary["temporary_directory_removed"]
    assert list(tmp_path.iterdir()) == []
