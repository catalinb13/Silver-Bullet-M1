"""Exercise the actual launcher with an isolated state directory and disposable child."""
import fcntl
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch


class Launcher(unittest.TestCase):
    def setUp(self):
        state = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        with patch.dict(os.environ, XDG_STATE_HOME=state.name):
            self.ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "nemo-launcher"))["stop_server"].__globals__

    def test_transient_pressure_wait_is_bounded(self):
        busy = {"psi_some": 26, "psi_full": 23}
        clear = {"psi_some": 2, "psi_full": 1}
        samples = iter([busy, clear])
        with patch("time.sleep") as sleep:
            self.ns["read_mem_psi"] = lambda: next(samples)
            self.assertEqual(self.ns["wait_for_pressure"](), 1)
            self.ns["read_mem_psi"] = lambda: busy
            self.assertEqual(self.ns["wait_for_pressure"](), 12)
            self.assertEqual(sleep.call_count, 13)

    def test_expert_coverage_tracks_latest_launch(self):
        log = self.ns["LOG_FILE"]
        log.write_text("nemochonk: expert coverage 23/28 layers (5 staged)\n")
        tail = self.ns["LogTailer"](log)
        self.assertEqual(tail.residency, "23/28 layers covered, 5 staged")
        self.assertNotIn("degraded", tail.residency)
        with log.open("a") as out:
            out.write("launcher: starting\n")
        tail.poll()
        self.assertFalse(tail.residency)
        with log.open("a") as out:
            out.write("nemochonk: expert coverage 28/28 layers (0 staged)\n")
        tail.poll()
        self.assertEqual(tail.residency, "28/28 layers covered, 0 staged")

    def test_concurrent_launch_rejected(self):
        fd = os.open(self.ns["STATE_DIR"], os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.ns["_start_server"] = lambda _: self.fail("unexpected launch")
            self.assertEqual(self.ns["start_server"]({}), (False, "Another launch is in progress"))
        finally:
            os.close(fd)

    def test_stop_reaps_child(self):
        with subprocess.Popen(["sleep", "30"], start_new_session=True) as child:
            self.ns["_child"] = child
            self.ns["PID_FILE"].write_text(str(child.pid))
            try:
                self.assertEqual(self.ns["stop_server"](.5), (True, f"Stopped PID {child.pid}"))
                self.assertEqual(child.returncode, -15)
                self.assertFalse(self.ns["PID_FILE"].exists())
            finally:
                child.kill()

    def test_stale_pid_with_engine_name_in_argument(self):
        with subprocess.Popen(["bash", "-c", "read -r line", "rustingstrata"], stdin=subprocess.PIPE) as child:
            try:
                self.ns["PID_FILE"].write_text(str(child.pid))
                self.assertIsNone(self.ns["read_pid"]())
                self.assertIsNone(child.poll())
            finally:
                child.kill()

    def run_script(self, args, extra_env=None):
        env = dict(os.environ, NEMO_BIN="/bin/echo", NEMO_DRAFT_MODEL="/dev/null", STRATA_DFLASH="1")
        env.pop("STRATA_NEMO_SUFFIX", None)
        env.pop("STRATA_NEMO_SUFFIX_MAX", None)
        env.pop("STRATA_NEMO_PRELOAD_LAYERS", None)
        env.pop("STRATA_NEMO_ZERO_COPY_MB", None)
        env.pop("STRATA_NEMO_HOT_MB", None)
        env.update(extra_env or {})
        return subprocess.check_output(
                ["bash", "-c", 'taskset() { shift 2; "$@"; }; export -f taskset; exec "$@"',
                 "wrapper", str(self.ns["RUN_SCRIPT"]), *args], env=env, text=True).split()

    def test_script_defaults_generate_and_serve_to_dflash_suffix(self):
        for sub in ("serve", "generate"):
            self.assertEqual(self.run_script([sub, "--model", "custom.gguf"]),
                    [sub, "--draft-model", "/dev/null", "--spec-type", "suffix",
                     "--spec-draft-n-max", "15", "--model", "custom.gguf"])

    def test_script_uses_portable_draft_dir_and_q8_conversion(self):
        with tempfile.TemporaryDirectory() as models:
            draft_dir = Path(models) / "nemochonk" / "dflash2-nemochonk"
            draft_dir.mkdir(parents=True)
            probe = self.ns["STATE_DIR"] / "arg-probe"
            probe.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\nprintf 'Q8=%s\\n' \"${STRATA_DFLASH_Q8:-}\"\n")
            probe.chmod(0o755)
            got = self.run_script(["serve", "--model", "custom.gguf"], {
                "NEMO_BIN": str(probe),
                "NEMO_DRAFT_MODEL": "",
                "STRATA_MODELS_DIR": models,
            })
            i = got.index("--draft-model")
            self.assertEqual(got[i + 1], str(draft_dir))
            self.assertIn("Q8=1", got)

    def test_script_suffix_overrides_and_disable(self):
        self.assertEqual(self.run_script(["serve", "--model", "custom.gguf"], {"STRATA_NEMO_SUFFIX": "0"}),
                ["serve", "--draft-model", "/dev/null", "--model", "custom.gguf"])
        self.assertEqual(self.run_script(["serve", "--model", "custom.gguf"], {"STRATA_NEMO_SUFFIX_MAX": "1"}),
                ["serve", "--draft-model", "/dev/null", "--spec-type", "suffix",
                 "--spec-draft-n-max", "1", "--model", "custom.gguf"])
        self.assertEqual(self.run_script(["serve", "--model", "custom.gguf", "--spec-type", "none"]),
                ["serve", "--draft-model", "/dev/null", "--model", "custom.gguf", "--spec-type", "none"])
        self.assertEqual(self.run_script(["serve", "--model", "custom.gguf", "--mtp-model", "mtp.gguf"]),
                ["serve", "--model", "custom.gguf", "--mtp-model", "mtp.gguf"])

    def test_script_exports_partial_residency_defaults_and_respects_overrides(self):
        probe = self.ns["STATE_DIR"] / "probe-bin"
        probe.write_text("#!/bin/sh\nprintf '%s\\n%s\\n%s\\n' \"$STRATA_NEMO_PRELOAD_LAYERS\" \"$STRATA_NEMO_ZERO_COPY_MB\" \"$STRATA_NEMO_HOT_MB\"\n")
        probe.chmod(0o755)
        self.assertEqual(self.run_script(["serve"], {"NEMO_BIN": str(probe)}), ["28", "4096", "0"])
        overrides = {"NEMO_BIN": str(probe), "STRATA_NEMO_PRELOAD_LAYERS": "999",
                     "STRATA_NEMO_ZERO_COPY_MB": "999999", "STRATA_NEMO_HOT_MB": "512"}
        self.assertEqual(self.run_script(["serve"], overrides), ["999", "999999", "512"])

    def test_restart_requires_shutdown(self):
        self.ns.update(read_pid=lambda: 123, stop_server=lambda **kw: (False, "occupied"),
                       start_server=lambda cfg: self.fail("unexpected start"))
        self.assertEqual(self.ns["restart_server"](self.ns["DEFAULT_CFG"]), (False, "occupied"))

    def test_q8_disables_shell_default(self):
        env = self.ns["build_env"](dict(self.ns["DEFAULT_CFG"], dflash_quant="q8"))
        self.assertEqual(env["STRATA_DFLASH_Q4"], "0")

    def test_optimal_defaults_forwarded(self):
        env = self.ns["build_env"](self.ns["DEFAULT_CFG"])
        want = {
            "STRATA_DS_GPU_FRACTION": "0.78",
            "STRATA_DFLASH_BLOCK": "8",
            "STRATA_DFLASH_HEAD_ROWS": "131072",
            "STRATA_DFLASH_HISTORY": "4096",
            "STRATA_DFLASH_ADAPT": "1",
            "STRATA_DFLASH_MASK_RMS": "3e-05",
            "STRATA_DFLASH_Q_MODE": "minp",
            "STRATA_DFLASH_Q_SCALE": "1.0",
            "STRATA_DFLASH_Q4": "1",
            "STRATA_NEMO_FUSE_VERIFY": "1",
            "STRATA_NEMO_PRELOAD_LAYERS": "28",
            "STRATA_NEMO_ZERO_COPY_MB": "4096",
            "STRATA_NEMO_HOT_MB": "0",
            "STRATA_NEMO_READ_LINES": "256",
            "STRATA_NEMO_CACHE_SLOTS": "4",
            "STRATA_NEMO_CACHE_MB": "512",
            "STRATA_NEMO_PARK_SLOTS": "8",
            "STRATA_NEMO_PARK_MB": "2048",
            "STRATA_NEMO_PARK_DISK_GB": "16",
            "STRATA_NEMO_PRESSURE_SOME_MAX": "25",
            "STRATA_NEMO_PRESSURE_FULL_MAX": "25",
            "STRATA_NEMO_SWAP_DELTA_MAX_MB": "1024",
        }
        for key, value in want.items():
            self.assertEqual(env.get(key), value, key)
        off = self.ns["build_env"](dict(self.ns["DEFAULT_CFG"], dflash_adapt=False))
        self.assertEqual(off["STRATA_DFLASH_ADAPT"], "0")
        cmd = self.ns["build_cmd"](self.ns["DEFAULT_CFG"])
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "suffix")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "15")
        custom = self.ns["build_cmd"](dict(self.ns["DEFAULT_CFG"], suffix_draft_max=1))
        self.assertEqual(custom[custom.index("--spec-draft-n-max") + 1], "1")
        disabled = self.ns["build_cmd"](dict(self.ns["DEFAULT_CFG"], suffix=False))
        self.assertEqual(disabled[disabled.index("--spec-type") + 1], "none")
        plain = self.ns["build_cmd"](dict(self.ns["DEFAULT_CFG"], dflash=False))
        self.assertNotIn("--spec-type", plain)
        self.assertEqual(env["STRATA_NO_UPDATE_CHECK"], "1")
        strict = self.ns["build_env"](dict(self.ns["DEFAULT_CFG"], pressure_relaxed=False))
        self.assertEqual(
            (strict["STRATA_NEMO_PRESSURE_SOME_MAX"], strict["STRATA_NEMO_PRESSURE_FULL_MAX"],
             strict["STRATA_NEMO_SWAP_DELTA_MAX_MB"]), ("5", "2", "32"))

    def test_config_validation_rejects_bad_values(self):
        validate = self.ns["validate_cfg"]
        def cfg(**update):
            return dict(self.ns["DEFAULT_CFG"], **update)
        self.assertIsNone(validate(cfg()))
        for bad in (
            {"addr": "not-an-addr"}, {"addr": "127.0.0.1:0"}, {"addr": "127.0.0.1:70000"},
            {"addr": "::1:8080"}, {"ctx": 0}, {"ctx": "180000"}, {"chunk": True},
            {"threads": 0}, {"vram_margin": -1}, {"gpu_fraction": "0"},
            {"gpu_fraction": "1.5"}, {"dflash_quant": "q3"}, {"dflash_block": 17},
            {"suffix_draft_max": 0}, {"preload_layers": -1}, {"sidecache": 1},
            {"alias": "has space"}, {"dflash_mask_rms": float("nan")},
        ):
            self.assertIsNotNone(validate(cfg(**bad)), bad)

    def test_corrupt_config_warns_and_falls_back(self):
        self.ns["CFG_FILE"].write_text("{not json")
        err = []
        with patch("sys.stderr", new=type("E", (), {"write": lambda _, s: err.append(s), "flush": lambda _: None})()):
            cfg = self.ns["load_cfg"]()
        self.assertEqual(cfg, self.ns["DEFAULT_CFG"])
        self.assertTrue(any("warning:" in s for s in err))
        self.ns["CFG_FILE"].write_text('{"ctx": 0}')
        err.clear()
        with patch("sys.stderr", new=type("E", (), {"write": lambda _, s: err.append(s), "flush": lambda _: None})()):
            self.assertEqual(self.ns["load_cfg"](), self.ns["DEFAULT_CFG"])
        self.assertTrue(any("ctx" in s for s in err))

    def test_log_rotation_keeps_one_backup(self):
        log = self.ns["LOG_FILE"]
        log.write_text("first\n" * 20)
        self.assertTrue(self.ns["rotate_log"](log, max_bytes=10))
        self.assertFalse(log.exists())
        self.assertTrue(log.with_name(log.name + ".1").exists())
        log.write_text("small\n")
        self.assertFalse(self.ns["rotate_log"](log, max_bytes=100))

    def test_start_reports_immediate_exit_and_clears_pid(self):
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cfg = dict(self.ns["DEFAULT_CFG"], addr=f"127.0.0.1:{port}", dflash=False)
        self.ns["BIN_PATH"] = Path("/bin/true")
        self.ns["wait_for_pressure"] = lambda: 0
        ok, msg = self.ns["start_server"](cfg)
        self.assertFalse(ok)
        self.assertIn("exited with status 0", msg)
        self.assertFalse(self.ns["PID_FILE"].exists())

    def test_invalid_config_does_not_stop_or_launch(self):
        self.ns["read_pid"] = lambda: 123
        self.ns["stop_server"] = lambda **kw: self.fail("unexpected stop")
        ok, msg = self.ns["restart_server"](dict(self.ns["DEFAULT_CFG"], ctx=0))
        self.assertFalse(ok)
        self.assertIn("Invalid config", msg)

    def test_stop_removes_stale_pid_file(self):
        self.ns["PID_FILE"].write_text("99999999\n")
        ok, msg = self.ns["stop_server"]()
        self.assertFalse(ok)
        self.assertIn("stale PID file", msg)
        self.assertFalse(self.ns["PID_FILE"].exists())

    def test_stop_refuses_unrelated_alive_pid_and_keeps_file(self):
        with subprocess.Popen(["sleep", "30"]) as child:
            try:
                self.ns["PID_FILE"].write_text(f"{child.pid}\n")
                ok, msg = self.ns["stop_server"]()
                self.assertFalse(ok)
                self.assertIn("unrelated process", msg)
                self.assertTrue(self.ns["PID_FILE"].exists())
                self.assertIsNone(child.poll())
            finally:
                child.kill()

    def test_script_fails_fast_when_draft_model_missing(self):
        env = dict(os.environ, NEMO_DRAFT_MODEL="/nonexistent/draft.gguf", STRATA_DFLASH="1", NEMO_BIN="/bin/true")
        env.pop("NEMO_MODEL", None)
        r = subprocess.run([
            "bash", str(Path(__file__).resolve().parents[1] / "run-nemochonk-q3.sh"),
            "serve", "--model", "/nonexistent/model.gguf", "--addr", "127.0.0.1:0",
        ], env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 2)
        self.assertIn("draft model not found", r.stderr)
        # Opting out of DFlash still dispatches to the binary (missing model is the binary's error).
        env["STRATA_DFLASH"] = "0"
        r = subprocess.run([
            "bash", str(Path(__file__).resolve().parents[1] / "run-nemochonk-q3.sh"),
            "serve", "--model", "/nonexistent/model.gguf", "--addr", "127.0.0.1:0",
        ], env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("draft model not found", r.stderr)

    def test_config_file_save_is_valid_json(self):
        cfg = dict(self.ns["DEFAULT_CFG"], ctx=4096)
        self.ns["save_cfg"](cfg)
        self.assertEqual(self.ns["load_cfg"](), cfg)
        self.assertFalse(self.ns["CFG_FILE"].with_name(self.ns["CFG_FILE"].name + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
