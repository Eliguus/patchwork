"""Budgets must distinguish measurements, calculations and unknowns."""

from datetime import date

import pytest

from patchwork.budget import execution_budget


def test_measured_budget_includes_disk_and_conditional_calendar_date():
    text = execution_budget(40, 2, 2, 15, 8, 12, date(2026, 12, 25))
    assert "160 runs" in text and "40.0 hours" in text
    assert "5 day(s)" in text and "2026-12-30" in text
    assert "12 GiB" in text and "excludes unmeasured setup" in text


def test_unmeasured_inputs_are_never_invented():
    text = execution_budget(3, 2, 1, None, 8)
    assert "6 runs" in text
    assert "Total trajectory hours: TBD" in text
    assert "finish date (UTC): TBD" in text and "disk needed: TBD" in text


@pytest.mark.parametrize("minutes,hours,disk", [
    (0, 8, None), (-1, 8, None), (float("nan"), 8, None),
    (1, 0, None), (1, 25, None), (1, float("inf"), None), (1, 8, -1)])
def test_invalid_budget_inputs_are_refused(minutes, hours, disk):
    with pytest.raises(ValueError):
        execution_budget(3, 2, 1, minutes, hours, disk)
