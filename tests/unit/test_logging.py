import io
import json
import logging

import pytest

from helios.logging import configure_logging, log_event, logger
from tests.e2e.test_success import _finish, _milestone, _pass, _plan
from tests.support.harness import Harness
from tests.support.scripted_llm import text


@pytest.fixture
def output() -> io.StringIO:
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    stream = io.StringIO()
    configure_logging(stream=stream)
    yield stream  # type: ignore[misc]
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def _lines(output: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_lines_are_json_and_redacted(output: io.StringIO) -> None:
    log_event("sent", to="alice@example.com", tags=["a@b.co"], nested={"k": "c@d.co"}, missing=None)
    try:
        raise RuntimeError("password=hunter2hunter2")
    except RuntimeError:
        logging.getLogger("helios.child").exception("failed for bob@example.com")

    event, failure = _lines(output)
    assert event["message"] == "sent" and event["level"] == "info" and "missing" not in event
    assert "@" not in json.dumps(event)
    assert "bob@" not in str(failure["message"]) and "hunter2" not in str(failure["exception"])


async def test_every_commit_is_logged_without_content(output: io.StringIO) -> None:
    harness = Harness(
        planner=[_plan(_milestone("m1"))],
        workers={"m1": [_finish("secret-summary")]},
        verifier=[_pass()],
        synthesizer=[text("secret-reply")],
    )
    await harness.run("secret-goal")

    lines = _lines(output)
    assert [line["message"] for line in lines] == [
        "run_started",
        "plan_committed",
        "milestone_started",
        "milestone_result",
        "run_settled",
        "run_finished",
    ]
    assert len({line["run_id"] for line in lines}) == 1
    assert lines[3]["milestone_id"] == "m1" and lines[3]["attempt"] == 1
    assert lines[3]["outcome"] == "finished"
    assert "secret-" not in output.getvalue()
