"""Interactive elements with no accessible name are marked in the digest, so an agent reports them
instead of skipping them (and cannot mistake its own selector failure for an app bug)."""

import json
import re

import pytest

from agentic_explorer.orchestration.findings import validate_contract_entry
from agentic_explorer.orchestration.graph_base import BROWSER_AGENT_RULES
from agentic_explorer.tools.browser import engine

MARK = "NO_ACCESSIBLE_NAME"


# --- the digest ---------------------------------------------------------------------------

def _snap(*elements, source="dom_walk"):
    return {"url": "https://app.test/", "title": "T", "source": source, "elements": list(elements)}


def _el(selector, label=None, no_name=False, tag="button", interactive=True):
    return {"tag": tag, "role": None, "selector": selector, "interactive": interactive,
            "testSubj": None, "id": None, "name": label, "text": None, "noName": True if no_name else None}


def test_an_element_without_an_accessible_name_is_marked():
    text = engine._format_snapshot_for_llm(_snap(_el("div.toolbar > button.icon-btn", no_name=True)))
    line = next(line for line in text.splitlines() if "icon-btn" in line)
    assert line.rstrip().endswith(MARK)


def test_a_named_element_is_not_marked():
    text = engine._format_snapshot_for_llm(_snap(_el("button#save", label="Save")))
    assert MARK not in text


def test_the_digest_counts_them_once_at_the_top():
    text = engine._format_snapshot_for_llm(
        _snap(_el("button.a", no_name=True), _el("button.b", no_name=True), _el("button#ok", label="OK")))
    assert text.count("2 interactive element(s) have no accessible name") == 1
    assert text.index("2 interactive element(s)") < text.index("button.a")


def test_a_page_where_every_element_has_a_name_has_no_a11y_line():
    assert "accessible name" not in engine._format_snapshot_for_llm(_snap(_el("button#ok", label="OK")))


def test_the_accessibility_tree_form_marks_empty_names_on_interactive_roles():
    ax = _snap(
        {"role": "button", "name": "", "depth": 1},
        {"role": "button", "name": "Save", "depth": 1},
        {"role": "heading", "name": "", "depth": 1},      # not interactive: nothing to name
        {"role": "link", "name": None, "depth": 1},
        source="accessibility_tree",
    )
    lines = engine._format_snapshot_for_llm(ax).splitlines()
    marked = [line for line in lines if line.rstrip().endswith(MARK)]
    assert len(marked) == 2
    assert any("role=button" in line for line in marked) and any("role=link" in line for line in marked)
    assert not any("role=heading" in line for line in marked)


# --- the detection in a real browser (skipped where Chromium is not installed) --------------------

PAGE = """<!doctype html><html lang="en"><body>
<button id="icon-only"><svg width="16" height="16"><path d="M0 0h16v16H0z"/></svg></button>
<button id="with-text">Save</button>
<button id="with-aria" aria-label="Close">&times;</button>
<button id="with-title" title="Help">?</button>
<button id="with-labelledby" aria-labelledby="lbl"></button><span id="lbl">Menu</span>
<a id="link-empty" href="/x"><svg width="8" height="8"><path d="M0 0h8v8H0z"/></svg></a>
<a id="link-text" href="/y">Home</a>
<a id="anchor-no-href">just an anchor</a>
<input id="in-unlabeled" type="text">
<input id="in-labeled" type="text"><label for="in-labeled">Name</label>
<input id="in-placeholder" type="text" placeholder="Search">
<input id="in-submit" type="submit" value="Send">
<select id="sel-unlabeled"><option>a</option></select>
<div role="button" id="role-button-empty" style="width:20px;height:20px"></div>
<button id="hidden" style="display:none"></button>
</body></html>"""


@pytest.fixture(scope="module")
def browser_page():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True)
        except Exception as exc:  # pragma: no cover - depends on the machine
            pytest.skip(f"Chromium is not installed: {exc}")
        page = browser.new_page()
        page.set_content(PAGE)
        yield page
        browser.close()


def _walk(page):
    return page.evaluate(engine._DOM_SNAPSHOT_JS, {"limit": 200, "skipTags": list(engine._SKIP_TAGS)})["elements"]


def _element(elements, element_id):
    return next(e for e in elements if e["selector"].endswith("#" + element_id) or e["selector"] == f"#{element_id}")


@pytest.mark.parametrize("element_id, nameless", [
    ("icon-only", True), ("with-text", False), ("with-aria", False), ("with-title", False),
    ("with-labelledby", False), ("link-empty", True), ("link-text", False),
    ("in-unlabeled", True), ("in-labeled", False), ("in-placeholder", False), ("in-submit", False),
    ("sel-unlabeled", True), ("role-button-empty", True),
])
def test_the_walk_decides_the_accessible_name_like_a_browser_would(browser_page, element_id, nameless):
    assert bool(_element(_walk(browser_page), element_id).get("noName")) is nameless


def test_a_hidden_element_is_not_reported(browser_page):
    assert not any(e["selector"].endswith("#hidden") for e in _walk(browser_page))


def test_an_anchor_without_href_is_not_asked_for_a_name(browser_page):
    assert not _element(_walk(browser_page), "anchor-no-href").get("noName")


# --- the selector policy --------------------------------------------------------------------------

@pytest.mark.parametrize("selector", [
    "button.icon-btn:last-of-type", "li:first-child", "td:last-child", "tr:first-of-type",
    "p:only-child", "div:only-of-type", "li:nth-last-child(2)", "li:nth-last-of-type(1)",
    "ul > li:LAST-CHILD",
])
def test_positional_pseudo_classes_are_rejected(selector):
    assert engine._validate_selector(selector).startswith("BRITTLE_SELECTOR_REJECTED")


@pytest.mark.parametrize("selector", [
    "[data-test-subj='save']", "#login-button", "button[aria-label='Close']", "text=Checkout",
    "button.icon-btn", "div.toolbar > button.icon-btn", "input:not(:disabled)", "li:has(a)", ":is(h1, h2)",
])
def test_stable_selectors_are_still_accepted(selector):
    assert engine._validate_selector(selector) is None


# --- the prompt -------------------------------------------------------------------------------------

def test_the_prompt_tells_the_agent_what_to_do_with_a_nameless_element():
    assert MARK in BROWSER_AGENT_RULES
    assert "Do not skip it" in BROWSER_AGENT_RULES


def test_the_prompt_separates_a_selector_failure_from_an_app_bug():
    assert "probably your selector" in BROWSER_AGENT_RULES


def test_the_prompt_examples_still_follow_the_contract():
    blocks = [b for b in re.findall(r"<bugs_found>(.*?)</bugs_found>", BROWSER_AGENT_RULES, re.DOTALL)
              if b.lstrip().startswith("[")]
    assert blocks
    for raw in blocks:
        for entry in json.loads(raw):
            assert validate_contract_entry(entry) == [], entry
