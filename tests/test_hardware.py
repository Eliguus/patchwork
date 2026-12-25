"""Regression checks for host-versus-container resource accounting; no dependencies."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from patchwork.hardware import cpu_quota, memory_status, usable_cpu_threads


class ResourceTests(unittest.TestCase):
    """Exercise the resource files that differ between a laptop and a hosted GPU."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.meminfo = self.root / "meminfo"
        self.meminfo.write_text("MemTotal: 500000000 kB\nMemAvailable: 350000000 kB\n")

    def test_workspace_memory_wins_over_host_memory(self):
        (self.root / "memory.max").write_text("50000000000")
        (self.root / "memory.current").write_text("24000000000")
        status = memory_status(self.meminfo, self.root)
        self.assertEqual(status["effective_total_bytes"], 50000000000)
        self.assertEqual(status["effective_available_bytes"], 26000000000)

    def test_unlimited_cgroup_uses_host_and_exhaustion_is_zero(self):
        (self.root / "memory.max").write_text("max")
        (self.root / "memory.current").write_text("0")
        self.assertEqual(memory_status(self.meminfo, self.root)["effective_available_bytes"],
                         350000000 * 1024)
        (self.root / "memory.max").write_text("100")
        (self.root / "memory.current").write_text("110")
        self.assertEqual(memory_status(self.meminfo, self.root)["effective_available_bytes"], 0)

    def test_missing_or_malformed_files_preserve_unknowns(self):
        self.assertIsNone(memory_status(self.root / "missing", self.root)[
            "effective_available_bytes"])
        (self.root / "memory.max").write_text("broken")
        self.assertIsNone(memory_status(self.meminfo, self.root)["cgroup_remaining_bytes"])

    def test_cgroup_v1_memory(self):
        (self.root / "memory").mkdir()
        (self.root / "memory/memory.limit_in_bytes").write_text("1000")
        (self.root / "memory/memory.usage_in_bytes").write_text("400")
        self.assertEqual(memory_status(self.meminfo, self.root)["effective_available_bytes"], 600)
        (self.root / "memory/memory.limit_in_bytes").write_text(str(2**63 - 4096))
        self.assertIsNone(memory_status(self.meminfo, self.root)["cgroup_limit_bytes"])

    def test_fractional_cpu_quota(self):
        (self.root / "cpu.max").write_text("765000 100000")
        self.assertEqual(cpu_quota(self.root), 7.65)
        (self.root / "cpu.max").write_text("max 100000")
        self.assertIsNone(cpu_quota(self.root))

    def test_inactive_clean_file_cache_is_available_for_the_model(self):
        (self.root / "memory.max").write_text("50000")
        (self.root / "memory.current").write_text("49900")
        (self.root / "memory.stat").write_text(
            "inactive_file 27000\nfile_dirty 1000\nfile_writeback 500\n")
        status = memory_status(self.meminfo, self.root)
        self.assertEqual(status["cgroup_remaining_bytes"], 100)
        self.assertEqual(status["cgroup_reclaimable_file_bytes"], 25500)
        self.assertEqual(status["effective_available_bytes"], 25600)

    def test_dirty_cache_never_creates_extra_headroom(self):
        (self.root / "memory.max").write_text("50000")
        (self.root / "memory.current").write_text("49900")
        (self.root / "memory.stat").write_text("inactive_file 100\nfile_dirty 1000\n")
        self.assertEqual(memory_status(self.meminfo, self.root)["effective_available_bytes"], 100)

    def test_cgroup_v1_cpu_and_missing_quota(self):
        self.assertIsNone(cpu_quota(self.root))
        (self.root / "cpu").mkdir()
        (self.root / "cpu/cpu.cfs_quota_us").write_text("200000")
        (self.root / "cpu/cpu.cfs_period_us").write_text("100000")
        self.assertEqual(cpu_quota(self.root), 2)

    def test_model_threads_respect_fractional_workspace_quota(self):
        with patch("patchwork.hardware.cpu_quota", return_value=7.65), \
                patch("patchwork.hardware.os.sched_getaffinity", return_value=set(range(96)),
                      create=True):
            self.assertEqual(usable_cpu_threads(), 7)


if __name__ == "__main__":
    unittest.main()
