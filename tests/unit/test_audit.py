import asyncio
import json
from pathlib import Path

import pytest

from helios.audit import AuditChainError, AuditEntry, JsonlAuditSink, verify_audit_log
from helios.cli import main


def _entry(number: int) -> AuditEntry:
    return AuditEntry(
        event="run_started", run_id=f"r{number}", user_id="u", session_id="s", details={"n": number}
    )


@pytest.fixture
async def log(tmp_path: Path) -> Path:
    path = tmp_path / "audit" / "log.jsonl"
    for number in range(4):
        await JsonlAuditSink(path).emit(_entry(number))
    return path


async def test_chain_is_valid_and_survives_reopening(log: Path) -> None:
    count, head = verify_audit_log(log)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert count == 4 and head == records[-1]["sha256"]
    assert [record["seq"] for record in records] == [1, 2, 3, 4]
    assert records[1]["prev_sha256"] == records[0]["sha256"]
    assert log.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("tamper", ["edit", "delete", "reorder", "garbage"])
async def test_tampering_is_detected(
    log: Path, tamper: str, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = log.read_text().splitlines()
    if tamper == "edit":
        lines[1] = lines[1].replace('"r1"', '"r9"')
    elif tamper == "delete":
        del lines[1]
    elif tamper == "reorder":
        lines[1], lines[2] = lines[2], lines[1]
    else:
        lines[1] = "{"
    log.write_text("\n".join(lines) + "\n")
    with pytest.raises(AuditChainError, match="line 2"):
        verify_audit_log(log)
    assert main(["audit-verify", str(log)]) == 1
    assert "broken at line 2" in capsys.readouterr().err


async def test_concurrent_writers_keep_one_chain(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    await asyncio.gather(*(JsonlAuditSink(path).emit(_entry(n)) for n in range(25)))
    assert verify_audit_log(path)[0] == 25
    assert main(["audit-verify", str(path)]) == 0
