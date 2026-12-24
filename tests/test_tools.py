"""Tools: edits, viewers, the edit guard, symbol lookup and test summaries."""

import json

import pytest

from patchwork.config import FACTORIAL_CELLS, AgentConfig, Limits
from patchwork.sandbox import ExecResult
from patchwork.tools import (
    Toolbox,
    ToolError,
    clip,
    find_definitions,
    replace_once,
    summarise_pytest,
    syntax_error,
)


def box_of(memory, files, factors="", **limits):
    sandbox = memory(files)
    return Toolbox(AgentConfig("x", factors, limits=Limits(**limits)), sandbox), sandbox


def edit(tools, path, old, new):
    return tools.call("edit_file", {"path": path, "old_text": old, "new_text": new})


def test_edit_no_match_and_several_matches():
    with pytest.raises(ToolError, match="not found"):
        replace_once(b"a\n", "b", "c")
    with pytest.raises(ToolError, match="2 times"):
        replace_once(b"a a\n", "a", "c")


def test_edit_keeps_crlf_and_accepts_lf_from_the_model():
    assert replace_once(b"a\r\nb\r\nc\r\n", "a\nb", "x\ny") == b"x\r\ny\r\nc\r\n"


def test_edit_leaves_mixed_line_endings_alone():
    assert replace_once(b"a\r\nb\nc", "b", "x") == b"a\r\nx\nc"


def test_edit_unicode_and_binary():
    assert replace_once("naïve = 'ß'\n".encode(), "ß", "日本") == "naïve = '日本'\n".encode()
    with pytest.raises(ToolError, match="UTF-8"):
        replace_once(b"\xff\xfe\x00", "a", "b")


def test_edit_missing_file_and_new_file(memory):
    tools, box = box_of(memory, {"a.py": "x = 1\n"})
    out, ok = edit(tools, "nope.py", "a", "b")
    assert not ok and "not found" in out
    assert edit(tools, "new.py", "", "y = 2\n")[1]
    assert box.files["new.py"] == b"y = 2\n"
    out, ok = edit(tools, "a.py", "", "z")
    assert not ok and box.files["a.py"] == b"x = 1\n"


def test_guard_rejects_broken_edit_only_when_on(memory):
    for factors, written in (("", True), ("bd", False)):
        tools, box = box_of(memory, {"a.py": "x = 1\n"}, factors)
        out, ok = edit(tools, "a.py", "x = 1", "x = (")
        assert ok is written
        assert (box.files["a.py"] == b"x = (\n") is written
        if not written:
            assert "rejected" in out and "line 1" in out


def test_guard_allows_edits_to_files_that_were_already_broken(memory):
    tools, box = box_of(memory, {"a.py": "x = (\ny = 1\n"}, "bd")
    assert edit(tools, "a.py", "y = 1", "y = 2")[1]


def test_syntax_check_by_file_type():
    assert syntax_error("a.json", b"{") and syntax_error("a.toml", b"= 1")
    assert syntax_error("a.md", b"((") is None
    assert syntax_error("a.py", "s = 'é'\n".encode()) is None


def test_each_cell_offers_the_right_tools(memory):
    for cell in FACTORIAL_CELLS:
        tools, _ = box_of(memory, {}, cell)
        names = {s["function"]["name"] for s in tools.schemas}
        expected = {"bash", "view_file", "edit_file", "submit"}
        expected |= {"search", "find_symbol"} if "a" in cell else set()
        expected |= {"run_tests"} if "c" in cell else set()
        assert names == expected


def test_window_viewer(memory):
    tools, _ = box_of(memory, {"a.py": "".join(f"line{i}\n" for i in range(1, 251))}, "ad")
    out, _ = tools.call("view_file", {"path": "a.py", "line": "120"})
    assert "lines 120-219 of 250" in out and "  120 line120" in out and "line220" not in out
    assert "lines 250-250" in tools.call("view_file", {"path": "a.py", "line": 9999})[0]
    empty, _ = box_of(memory, {"e.py": ""}, "ad")
    assert empty.call("view_file", {"path": "e.py"})[1]


def test_symbol_lookup():
    source = b"class A:\n    def go(self):\n        return go\n\ndef go():\n    pass\n"
    assert [(a, b) for a, b, _ in find_definitions(source, "go")] == [(2, 3), (5, 6)]
    assert find_definitions(source, "missing") == []


@pytest.mark.parametrize("name,args", [
    ("nothing", "{}"), ("bash", "{bad json"), ("bash", "{}"), ("bash", '{"command": 3}'),
    ("bash", '{"command": "ls", "extra": "1"}'), ("bash", "[]")])
def test_malformed_calls_are_errors_the_model_can_read(memory, name, args):
    tools, _ = box_of(memory, {})
    out, ok = tools.call(name, args)
    assert not ok and out.startswith("Error:")


def test_output_is_clipped_and_timeouts_are_reported(memory):
    assert clip("a" * 50 + "END", 20).endswith("END")
    tools, box = box_of(memory, {}, max_output_chars=1000)
    box.answers = {"loop": ExecResult(124, "x" * 5000, True)}
    out, ok = tools.call("bash", json.dumps({"command": "loop"}))
    assert ok and len(out) < 1100 and "stopped after" in out


def test_pytest_summary():
    log = ("F.\n====\nE   assert 1 == 2\n==== short test summary info ====\n"
           "FAILED t.py::test_a - assert 1 == 2\n1 failed, 1 passed in 0.1s\n")
    out = summarise_pytest(log)
    assert out.splitlines()[0] == "1 failed, 1 passed in 0.1s"
    assert "FAILED t.py::test_a" in out and "E   assert 1 == 2" in out
    assert "did not finish" in summarise_pytest("Killed")
