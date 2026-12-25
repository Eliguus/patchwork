"""A passing summary does not override a grading timeout."""

import unittest
from unittest.mock import Mock

from patchwork.grading import grade
from patchwork.sandbox import ExecResult
from patchwork.tasks import Task


class GradingTimeoutTests(unittest.TestCase):
    """Simulate a test process that prints results and then stalls during teardown."""

    def test_timeout_after_passing_summary_is_unresolved(self):
        task = Task("timeout", "example/repo", "base", "2026-12-25", "image", "issue",
                    "", "", "", ("test_a.py::test_fix",), (), "pytest -rA")
        box = Mock()
        box.exec.side_effect = [
            ExecResult(0, ""),
            ExecResult(124, "=== short test summary info ===\nPASSED test_a.py::test_fix\n",
                       timed_out=True)]
        result = grade(box, task, "")
        self.assertEqual(result.fixed, 1)
        self.assertFalse(result.resolved)
        self.assertEqual(result.reason, "tests timed out")


if __name__ == "__main__":
    unittest.main()
