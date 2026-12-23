"""Subprocess integration test for SQLite restart persistence."""

import json
import subprocess
import sys
from pathlib import Path

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/83_process_restart_persistence.py"
)
RESULT_PREFIX = "AION79B_RESULT="


def test_sqlite_state_survives_processes_and_memory_does_not(tmp_path: Path):
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--temp-parent", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result_lines = [
        line for line in completed.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    ]
    assert len(result_lines) == 1, completed.stdout
    summary = json.loads(result_lines[0][len(RESULT_PREFIX) :])
    a, b, c = (summary["processes"][role] for role in ("A", "B", "C"))
    m1, m2 = (summary["processes"][role] for role in ("M1", "M2"))

    assert all(item["returncode"] == 0 for item in (a, b, c, m1, m2))
    assert a["final_state"]["execution_count"] == 3
    assert len(a["final_state"]["history"]) == 3
    assert b["restored_state"] == a["final_state"]
    assert b["restored_checkpoint_id"] == a["latest_checkpoint_id"]
    assert b["node_calls_before"] == 0
    assert b["node_calls"] == 2
    assert b["final_state"]["execution_count"] == 5
    assert len(b["final_state"]["history"]) == 5
    assert set(a["history_ids"]) <= set(b["restored_history_ids"])
    assert c["latest_state"] == b["final_state"]
    assert c["latest_checkpoint_id"] == b["latest_checkpoint_id"]
    assert c["historical_state"] == a["final_state"]
    assert c["historical_checkpoint_id"] == a["latest_checkpoint_id"]
    assert c["node_calls"] == 0
    assert c["inspection_unchanged_id"]
    assert c["inspection_unchanged_state"]
    assert c["inspection_unchanged_history"]
    assert c["parent_references_resolved"] == c["snapshots_with_parent"]
    assert m1["final_state"]["execution_count"] == 3
    assert m1["node_calls"] == 3
    assert m2["state_before_invoke"]["values"] == {}
    assert m2["state_before_invoke"]["checkpoint_id"] is None
    assert m2["node_calls"] == 0
    assert summary["database_removed_after_temporary_directory"]
    assert summary["database_existed_before_cleanup"]
    assert list(tmp_path.iterdir()) == []
