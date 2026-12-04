"""Tests for the ROCm autorun launcher."""

import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = PROJECT_ROOT / "start_acestep_rocm.sh"


class TestRocmLauncher(unittest.TestCase):
    """Verify launcher behavior without loading models or using a GPU."""

    def setUp(self) -> None:
        """Create an isolated project with a recording Python executable."""
        self.assertTrue(LAUNCHER.is_file(), "start_acestep_rocm.sh is missing")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.project = Path(self.temp_dir.name) / "project"
        self.project.mkdir()
        self.script = self.project / LAUNCHER.name
        shutil.copy2(LAUNCHER, self.script)
        self.capture = Path(self.temp_dir.name) / "capture.txt"
        self.python = self.project / ".venv" / "bin" / "python"
        self.python.parent.mkdir(parents=True)
        self.python.write_text(
            """#!/usr/bin/env bash
{
    printf 'PWD=%s\\n' "$PWD"
    printf 'LD_LIBRARY_PATH=%s\\n' "${LD_LIBRARY_PATH-}"
    printf 'HF_HUB_OFFLINE=%s\\n' "${HF_HUB_OFFLINE-<unset>}"
    printf 'TRANSFORMERS_OFFLINE=%s\\n' "${TRANSFORMERS_OFFLINE-<unset>}"
    printf 'ACESTEP_LM_BACKEND=%s\\n' "${ACESTEP_LM_BACKEND-}"
    printf 'ACESTEP_COMPILE_MODEL=%s\\n' "${ACESTEP_COMPILE_MODEL-}"
    printf 'ARG=%s\\n' "$@"
} > "$CAPTURE_FILE"
""",
            encoding="utf-8",
        )
        self.python.chmod(self.python.stat().st_mode | stat.S_IXUSR)
        self.runtime_lib = self.project / "runtime" / "rocm-7.2" / "lib"
        self.runtime_lib.mkdir(parents=True)

    def run_launcher(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the launcher from outside the project directory."""
        env = os.environ.copy()
        env["CAPTURE_FILE"] = str(self.capture)
        return subprocess.run(
            ["bash", str(self.script), *args],
            cwd=self.temp_dir.name,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def read_capture(self) -> dict[str, str | list[str]]:
        """Read environment and arguments captured by the fake Python."""
        self.assertTrue(self.capture.is_file(), "Python was not executed")
        values: dict[str, str | list[str]] = {"ARG": []}
        for line in self.capture.read_text(encoding="utf-8").splitlines():
            key, value = line.split("=", 1)
            if key == "ARG":
                values[key].append(value)
            else:
                values[key] = value
        return values

    def test_help_is_russian_and_does_not_require_python(self) -> None:
        """The help option documents usage without launching the app."""
        self.python.unlink()
        result = self.run_launcher("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Использование", result.stdout)
        self.assertIn("--no-lm", result.stdout)
        self.assertFalse(self.capture.exists())

    def test_default_launch_preserves_rocm_and_uses_local_models(self) -> None:
        """Defaults use the project venv, private ROCm libs, and offline mode."""
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        captured = self.read_capture()
        self.assertEqual(captured["PWD"], str(self.project))
        self.assertEqual(captured["LD_LIBRARY_PATH"], str(self.runtime_lib))
        self.assertEqual(captured["HF_HUB_OFFLINE"], "1")
        self.assertEqual(captured["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(captured["ACESTEP_LM_BACKEND"], "pt")
        self.assertEqual(captured["ACESTEP_COMPILE_MODEL"], "0")
        self.assertEqual(
            captured["ARG"],
            [
                "-m",
                "acestep.acestep_v15_pipeline",
                "--port",
                "7860",
                "--server-name",
                "127.0.0.1",
                "--language",
                "en",
                "--init_service",
                "true",
                "--init_llm",
                "true",
                "--backend",
                "pt",
                "--device",
                "cuda",
                "--config_path",
                "acestep-v15-turbo",
                "--lm_model_path",
                "acestep-5Hz-lm-1.7B",
            ],
        )

    def test_custom_network_launch_can_disable_lm_and_offline_mode(self) -> None:
        """CLI options change network, LM, address, port, and language settings."""
        result = self.run_launcher(
            "--port",
            "9000",
            "--host",
            "0.0.0.0",
            "--language",
            "ja",
            "--no-lm",
            "--online",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        captured = self.read_capture()
        self.assertEqual(captured["HF_HUB_OFFLINE"], "<unset>")
        self.assertEqual(captured["TRANSFORMERS_OFFLINE"], "<unset>")
        args = captured["ARG"]
        self.assertEqual(args[args.index("--port") + 1], "9000")
        self.assertEqual(args[args.index("--server-name") + 1], "0.0.0.0")
        self.assertEqual(args[args.index("--language") + 1], "ja")
        self.assertEqual(args[args.index("--init_llm") + 1], "false")
        self.assertNotIn("--lm_model_path", args)

    def test_missing_venv_has_actionable_error(self) -> None:
        """A missing virtual environment fails before model initialization."""
        self.python.unlink()
        result = self.run_launcher()
        self.assertEqual(result.returncode, 1)
        self.assertIn(".venv/bin/python", result.stderr)
        self.assertIn("ROCm", result.stderr)
        self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    unittest.main()
