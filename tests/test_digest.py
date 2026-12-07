"""Was the element a step acted on part of what the agent had been shown?

The agent sees a digest of at most 80 of the (up to 150) elements extracted from the page. A
selector it chose after a miss, or for an element beyond the cap, is one the model never saw;
the tape now says so instead of treating every step the same.
"""

import json
import os

import pytest

from agentic_explorer.reporting import append_action_tape_summary, write_report
from agentic_explorer.tools.browser import digest, engine


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    digest.forget_all()
    yield tmp_path
    digest.forget_all()
    engine._ACTION_TAPES.clear()


def _snap(n, url="https://app.test/cart"):
    return {"url": url, "title": "Cart", "source": "dom_walk", "elements": [
        {"tag": "button", "role": "button", "selector": f"button#btn-{i}", "interactive": True,
         "testSubj": f"action-{i}", "id": f"btn-{i}", "name": f"Action {i}"}
        for i in range(n)
    ]}


def _text(n):
    return engine._format_snapshot_for_llm(_snap(n))


# --- selector tokens --------------------------------------------------------------------

@pytest.mark.parametrize("selector, tokens", [
    ("[data-test-subj='save']", ["save"]),
    ('[data-test="login-button"]', ["login-button"]),
    ("input#user-name", ["user-name"]),
    ("button[aria-label='Close dialog']", ["close dialog"]),
    ("h3[data-test='error']", ["error"]),
    ("text=Checkout", ["checkout"]),
    ('button:has-text("Place order")', ["place order"]),
    ("[data-a='x1'][data-b='y2']", ["x1", "y2"]),
    ("button.error-button", ["error-button"]),
    ("div.login_container > div.login_wrapper", ["login_container", "login_wrapper"]),
    ("a[href='/home.html']", ["/home.html"]),          # a dot inside a value is not a class
    ("text=Total: $3.50", ["total: $3.50"]),            # nor is one inside a text selector
])
def test_the_specific_parts_of_a_selector(selector, tokens):
    assert digest.selector_tokens(selector) == tokens


@pytest.mark.parametrize("selector", ["button", "div > span", "", "a"])
def test_a_selector_with_nothing_specific_has_no_tokens(selector):
    assert digest.selector_tokens(selector) == []


# --- deciding -----------------------------------------------------------------------------

def test_an_element_in_the_digest_is_seen():
    assert digest.in_digest("[data-test-subj='action-3']", _text(10)) is True
    assert digest.in_digest("button#btn-3", _text(10)) is True


def test_an_element_that_is_not_in_the_digest_is_not():
    assert digest.in_digest("[data-test-subj='checkout']", _text(10)) is False


def test_an_element_beyond_the_80_cap_is_not_seen():
    text = _text(100)  # the digest shows 80 and says how many it left out
    assert "more elements truncated" in text
    assert digest.in_digest("[data-test-subj='action-5']", text) is True
    assert digest.in_digest("[data-test-subj='action-95']", text) is False


def test_every_specific_part_must_be_present():
    assert digest.in_digest("[data-test-subj='action-3'][aria-label='nope']", _text(10)) is False


def test_matching_ignores_case():
    assert digest.in_digest("[data-test-subj='ACTION-3']", _text(10)) is True


def test_a_selector_that_says_nothing_specific_is_undecided():
    assert digest.in_digest("button", _text(10)) is None


def test_with_no_digest_at_all_nothing_was_shown():
    assert digest.in_digest("[data-test-subj='save']", None) is False
    assert digest.in_digest("[data-test-subj='save']", "") is False


# --- wired into the command tool ------------------------------------------------------------

class _Page:
    url = "https://app.test/cart"


async def _run(snapshots, commands, monkeypatch, thread="t1"):
    queue = list(snapshots)

    async def fake_dispatch(page, action, params):
        return f"{action} done"

    async def fake_snapshot(page, limit=150):
        return queue.pop(0)

    monkeypatch.setattr(engine, "_dispatch", fake_dispatch)
    monkeypatch.setattr(engine, "extract_dom_snapshot", fake_snapshot)
    tool = engine.get_browser_command_tool(page=_Page())
    for command in commands:
        await tool.ainvoke({"command_json": json.dumps(command)}, config={"configurable": {"thread_id": thread}})
    return engine.get_action_tape(thread)


async def test_a_step_on_a_shown_element_is_recorded_as_seen(monkeypatch):
    tape = await _run([_snap(10), _snap(10)],
                      [{"action": "navigate", "url": "https://app.test/cart"},
                       {"action": "click", "selector": "[data-test-subj='action-3']"}], monkeypatch)
    assert tape[1]["in_digest"] is True
    assert tape[1]["digest"] == {"shown": 10, "total": 10}


async def test_a_step_on_an_element_the_agent_never_saw_is_flagged(monkeypatch):
    tape = await _run([_snap(100), _snap(100)],
                      [{"action": "navigate", "url": "https://app.test/cart"},
                       {"action": "click", "selector": "[data-test-subj='action-95']"}], monkeypatch)
    assert tape[1]["in_digest"] is False
    assert tape[1]["digest"] == {"shown": 80, "total": 100}


async def test_the_digest_in_force_is_the_one_before_the_step(monkeypatch):
    # The new element only appears in the digest returned *by* the click that revealed it.
    reveal = _snap(5)
    reveal["elements"].append({"tag": "button", "role": "button", "selector": "button#late", "interactive": True,
                               "testSubj": "late-one", "id": "late", "name": "Late"})
    tape = await _run([_snap(5), reveal, _snap(6)],
                      [{"action": "navigate", "url": "u"},
                       {"action": "click", "selector": "[data-test-subj='action-1']"},
                       {"action": "click", "selector": "[data-test-subj='late-one']"}], monkeypatch)
    assert tape[2]["in_digest"] is True  # it was in the digest the previous step returned


async def test_steps_without_a_selector_carry_no_flag(monkeypatch):
    tape = await _run([_snap(3)], [{"action": "navigate", "url": "https://app.test/cart"}], monkeypatch)
    assert "in_digest" not in tape[0] and "digest" not in tape[0]


async def test_an_undecidable_selector_is_not_flagged_either_way(monkeypatch):
    tape = await _run([_snap(3), _snap(3)], [{"action": "navigate", "url": "u"}, {"action": "click", "selector": "button"}], monkeypatch)
    assert "in_digest" not in tape[1]


async def test_acting_before_any_digest_was_shown_is_flagged(monkeypatch):
    tape = await _run([_snap(3)], [{"action": "click", "selector": "[data-test-subj='action-1']"}], monkeypatch)
    assert tape[0]["in_digest"] is False and tape[0]["digest"] == {"shown": 0, "total": 0}


async def test_the_get_dom_snapshot_tool_counts_as_showing_the_digest(monkeypatch):
    async def fake_snapshot(page, limit=150):
        return _snap(10)

    monkeypatch.setattr(engine, "extract_dom_snapshot", fake_snapshot)
    await engine.get_dom_snapshot_tool(page=_Page()).ainvoke({}, config={"configurable": {"thread_id": "t1"}})
    tape = await _run([_snap(10)], [{"action": "click", "selector": "[data-test-subj='action-4']"}], monkeypatch)
    assert tape[0]["in_digest"] is True


async def test_each_mission_has_its_own_digest(monkeypatch):
    await _run([_snap(10)], [{"action": "navigate", "url": "u"}], monkeypatch, thread="a")
    tape = await _run([_snap(10)], [{"action": "click", "selector": "[data-test-subj='action-1']"}], monkeypatch, thread="b")
    assert tape[0]["in_digest"] is False  # mission b was never shown anything


# --- what it changes downstream ---------------------------------------------------------------

def test_the_spec_says_when_it_replays_a_selector_the_agent_never_saw(clean):
    engine._ACTION_TAPES["t1"] = [
        {"ts": 1.0, "action": "navigate", "params": {"url": "https://app.test/cart"}, "ok": True},
        {"ts": 2.0, "action": "click", "params": {"selector": "[data-test-subj='action-95']"}, "ok": False,
         "error": "TimeoutError", "in_digest": False, "digest": {"shown": 80, "total": 100}},
    ]
    content = open(engine.generate_playwright_spec("t1", "Dead button"), encoding="utf-8").read()
    assert "NOT in the digest the agent was shown (80 of 100 elements)" in content


def test_a_step_the_agent_did_see_adds_no_comment(clean):
    engine._ACTION_TAPES["t1"] = [
        {"ts": 2.0, "action": "click", "params": {"selector": "[data-test-subj='a']"}, "ok": True,
         "in_digest": True, "digest": {"shown": 5, "total": 5}},
    ]
    steps = open(engine.generate_playwright_spec("t1", "x"), encoding="utf-8").read().split("--- BUG STEPS ---")[1]
    assert "digest" not in steps


def test_unseen_steps_are_counted():
    tape = [{"in_digest": False}, {"in_digest": True}, {}, {"in_digest": False}]
    assert digest.unseen_targets(tape) == 2
    assert digest.unseen_targets([]) == 0


def test_the_report_counts_steps_on_elements_outside_the_digest(clean):
    os.makedirs("report_t1")
    write_report("t1", "text")
    append_action_tape_summary("t1", tape_len=4, bugs_count=0, unseen_targets=2)
    assert "**Steps on elements outside the agent's digest:** 2" in (clean / "report_t1" / "test_report.md").read_text()


def test_the_report_is_unchanged_when_everything_was_seen(clean):
    os.makedirs("report_t1")
    write_report("t1", "text")
    append_action_tape_summary("t1", tape_len=4, bugs_count=0)
    assert "digest" not in (clean / "report_t1" / "test_report.md").read_text()
