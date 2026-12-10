import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import Args, FeatureTest, make_model, spec_num_ctx, state  # noqa: E402

from uai import code, fit, ollama, remove  # noqa: E402

M = make_model("alpha-9b", name="Alpha 9B", hf_repo="test-org/alpha-9b-GGUF", quants={"Q4_K_M": 5.5})


class CodeTests(FeatureTest):
    def patches(self, version="0.40.21", local=("my-ai:latest",), caps=("completion", "tools")):
        ps = [mock.patch.object(ollama, "installed", return_value=True),
              mock.patch.object(ollama, "exe", return_value="/usr/bin/ollama"),
              mock.patch.object(ollama, "version", return_value=version),
              mock.patch.object(ollama, "start_server", return_value=True),
              mock.patch.object(ollama, "list_local", return_value=list(local)),
              mock.patch.object(ollama, "show", return_value={"capabilities": list(caps)}),
              mock.patch.object(fit, "num_ctx_for", side_effect=spec_num_ctx),
              mock.patch("shutil.which", return_value="/usr/bin/x")]
        for p in ps:
            p.start()
            self.addCleanup(p.stop)

    def test_launch_argv(self):
        self.assertEqual(code.launch_argv("ollama", "claude", "my-ai"),
                         ["ollama", "launch", "claude", "--model", "my-ai"])

    def test_old_ollama(self):
        self.patches(version="0.14.2")
        with mock.patch("subprocess.call") as call:
            c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude"), {"budget_gb": 24}, [M])
        self.assertEqual(c, 1)
        self.assertIn("0.15", data["error"])
        self.assertIn("0.14.2", data["error"])
        self.assertTrue(data["update_hint"])
        call.assert_not_called()

    def test_json_command_and_context_warning(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 16384},
                    "model": {"id": "alpha-9b", "size_gb": 5.5}})
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="opencode"), {"budget_gb": 9.0}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(data["command"], ["ollama", "launch", "opencode", "--model", "my-ai:latest"])
        self.assertFalse(data["context"]["holds_64k"])
        self.assertTrue(any("64K" in w for w in data["warnings"]))

    def test_enough_memory_no_warning(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 65536},
                    "model": {"id": "alpha-9b", "size_gb": 5.5}})
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="codex"), {"budget_gb": 24}, [M])
        self.assertTrue(data["context"]["holds_64k"])
        self.assertFalse(any("64K" in w for w in data["warnings"]))

    def test_no_tools_warning(self):
        self.patches(caps=("completion",))
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude"), {"budget_gb": 24}, [M])
        self.assertTrue(any("tool calling" in w for w in data["warnings"]))

    def test_launches(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 65536}})
        with mock.patch("subprocess.call", return_value=0) as call:
            c, out, _ = self.run_cmd(code.cmd, Args(tool="claude"), {"budget_gb": 24}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(call.call_args[0][0], ["/usr/bin/ollama", "launch", "claude", "--model", "my-ai:latest"])
        self.assertIn("64K", out)

    def test_missing_my_ai(self):
        self.patches(local=())
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude"), {"budget_gb": 24}, [M])
        self.assertEqual(c, 1)

    def test_bad_tool(self):
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="vim"), {}, [])
        self.assertEqual(c, 2)

    # --mcp: an MCP server for this session only

    def test_parse_mcp(self):
        self.assertEqual(code.parse_mcp(["coop=https://coopwork.ai/mcp"]),
                         [{"name": "coop", "url": "https://coopwork.ai/mcp"}])
        # a bare url takes the first part of its host as name; an IP gets "mcp"
        self.assertEqual(code.parse_mcp(["https://coopwork.ai/mcp", "http://127.0.0.1:8080/mcp"]),
                         [{"name": "coopwork", "url": "https://coopwork.ai/mcp"},
                          {"name": "mcp", "url": "http://127.0.0.1:8080/mcp"}])
        # an "=" inside the url does not split it
        self.assertEqual(code.parse_mcp(["https://x.example/mcp?a=b"])[0]["url"], "https://x.example/mcp?a=b")
        self.assertEqual(code.parse_mcp(["my team!=https://x.example/mcp"])[0]["name"], "my-team")
        self.assertEqual(code.parse_mcp(None), [])
        for bad in (["coop=ftp://coopwork.ai"], ["coop"], ["coop=https://"],
                    ["a=https://x.example/mcp", "a=https://y.example/mcp"]):
            with self.assertRaises(ValueError):
                code.parse_mcp(bad)

    def test_mcp_warnings(self):
        local = code.mcp_warnings(code.parse_mcp(["http://localhost:8080/mcp", "lan=http://192.168.1.20:8080/mcp"]))
        self.assertFalse(any("plain http" in w for w in local))
        remote = code.mcp_warnings(code.parse_mcp(["team=http://coop.example.com/mcp"]))
        self.assertTrue(any("plain http" in w for w in remote))
        self.assertTrue(any("leaves it" in w for w in remote))
        self.assertEqual(code.mcp_warnings([]), [])

    def test_launch_argv_extra(self):
        self.assertEqual(code.launch_argv("ollama", "codex", "my-ai", ["-c", "x=1"]),
                         ["ollama", "launch", "codex", "--model", "my-ai", "--", "-c", "x=1"])

    def test_claude_mcp_config_after_dash(self):
        self.patches()
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude", mcp=["coop=https://coopwork.ai/mcp"]),
                                   {"budget_gb": 24}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(data["command"][:6], ["ollama", "launch", "claude", "--model", "my-ai:latest", "--"])
        self.assertEqual(data["command"][6], "--mcp-config")
        self.assertEqual(json.loads(data["command"][7]),
                         {"mcpServers": {"coop": {"type": "http", "url": "https://coopwork.ai/mcp"}}})
        self.assertEqual(data["mcp"], [{"name": "coop", "url": "https://coopwork.ai/mcp"}])
        self.assertEqual(data["env"], {})

    def test_codex_mcp_overrides(self):
        self.patches()
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="codex",
                                                  mcp=["coop=https://coopwork.ai/mcp", "http://localhost:8080/mcp"]),
                                   {"budget_gb": 24}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(data["command"][5:], ["--", "-c", 'mcp_servers.coop.url="https://coopwork.ai/mcp"',
                                               "-c", 'mcp_servers.localhost.url="http://localhost:8080/mcp"'])

    def test_opencode_mcp_file_no_extra_args(self):
        self.patches()
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="opencode", mcp=["coop=https://coopwork.ai/mcp"]),
                                   {"budget_gb": 24}, [M])
        self.assertEqual(c, 0)
        # no arguments after the model: ollama launch keeps sizing OpenCode's context
        self.assertEqual(data["command"], ["ollama", "launch", "opencode", "--model", "my-ai:latest"])
        path = data["env"]["OPENCODE_CONFIG"]
        self.assertEqual(Path(path).parent, state.HOME)
        self.assertEqual(json.loads(Path(path).read_text())["mcp"],
                         {"coop": {"type": "remote", "url": "https://coopwork.ai/mcp", "enabled": True}})

    def test_opencode_mcp_respects_own_config(self):
        self.patches()
        with mock.patch.dict("os.environ", {"OPENCODE_CONFIG": "/home/me/opencode.json"}):
            c, data, _ = self.run_json(code.cmd, Args(json=True, tool="opencode", mcp=["https://coopwork.ai/mcp"]),
                                       {"budget_gb": 24}, [M])
        self.assertEqual(c, 2)
        self.assertIn("OPENCODE_CONFIG", data["error"])

    def test_bad_mcp_stops_before_ollama(self):
        with mock.patch.object(ollama, "installed") as installed:
            c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude", mcp=["coop=ftp://x"]), {}, [])
        self.assertEqual(c, 2)
        self.assertIn("http or https", data["error"])
        installed.assert_not_called()

    def test_launches_opencode_with_mcp_env(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 65536}})
        with mock.patch("subprocess.call", return_value=0) as call:
            c, out, _ = self.run_cmd(code.cmd, Args(tool="opencode", mcp=["coop=https://coopwork.ai/mcp"]),
                                     {"budget_gb": 24}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(call.call_args[0][0], ["/usr/bin/ollama", "launch", "opencode", "--model", "my-ai:latest"])
        env = call.call_args[1]["env"]
        self.assertTrue(env["OPENCODE_CONFIG"].endswith(code.OPENCODE_MCP_FILE))
        self.assertEqual(env.get("PATH"), os.environ.get("PATH"))
        self.assertIn("MCP server for this session: coop", out)

    def test_remove_lists_opencode_mcp_file(self):
        self.patches()
        self.run_json(code.cmd, Args(json=True, tool="opencode", mcp=["https://coopwork.ai/mcp"]),
                      {"budget_gb": 24}, [M])
        items = remove.plan({}, [])
        self.assertEqual([i["name"] for i in items], [str(state.HOME / code.OPENCODE_MCP_FILE)])

    def test_launch_without_mcp_unchanged(self):
        self.patches()
        with mock.patch("subprocess.call", return_value=0) as call:
            self.run_cmd(code.cmd, Args(tool="codex"), {"budget_gb": 24}, [M])
        self.assertEqual(call.call_args[1], {})


class RemoveTests(FeatureTest):
    LOCAL = ["my-ai:latest", "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "llama3:8b", "their-own:latest"]

    def setUp(self):
        super().setUp()
        mf = state.HOME / "Modelfile"
        mf.write_text("FROM x\n")
        state.save({"my_ai": {"name": "my-ai", "ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 8192,
                              "modelfile": str(mf)},
                    "pulled": ["hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "hf.co/gone/already-removed:Q4_K_M"],
                    "ollama_installed_by_us": False})

    def test_plan_only_ours(self):
        items = remove.plan(state.load(), self.LOCAL)
        names = [i["name"] for i in items]
        self.assertIn("my-ai:latest", names)
        self.assertIn("hf.co/test-org/alpha-9b-GGUF:Q4_K_M", names)
        self.assertNotIn("llama3:8b", names)
        self.assertNotIn("their-own:latest", names)
        self.assertFalse(any("already-removed" in n for n in names))
        self.assertEqual(items[0]["name"], "my-ai:latest")

    def test_plan_outside_home_file_is_never_listed(self):
        st = state.load()
        st["my_ai"]["modelfile"] = os.path.abspath(__file__)
        self.assertFalse(any(i["kind"] == "file" for i in remove.plan(st, self.LOCAL)))

    def test_cmd_asks_each_and_removes_only_ours(self):
        answers = iter([True, False, True])
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=self.LOCAL), \
                mock.patch.object(remove.ui, "ask_yes_no", side_effect=lambda *a, **k: next(answers)) as ask, \
                mock.patch.object(ollama, "remove_model", return_value=True) as rm:
            c, out, _ = self.run_cmd(remove.cmd, Args(), {}, [])
        self.assertEqual(c, 0)
        self.assertEqual(ask.call_count, 3)
        rm.assert_called_once_with("my-ai:latest")
        st = state.load()
        self.assertFalse(st.get("my_ai"))
        self.assertIn("hf.co/test-org/alpha-9b-GGUF:Q4_K_M", st["pulled"])
        self.assertFalse((state.HOME / "Modelfile").exists())

    def test_json_without_yes_is_dry_run(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=self.LOCAL), \
                mock.patch.object(ollama, "remove_model") as rm:
            c, data, _ = self.run_json(remove.cmd, Args(json=True), {}, [])
        self.assertTrue(data["dry_run"])
        self.assertEqual(len(data["would_remove"]), 3)
        rm.assert_not_called()

    def test_ollama_uninstall_always_asks(self):
        st = state.load()
        st.update({"ollama_installed_by_us": True, "ollama_install_method": "brew", "my_ai": None, "pulled": []})
        state.save(st)
        (state.HOME / "Modelfile").unlink()
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=["llama3:8b"]), \
                mock.patch.object(remove.ui, "ask_yes_no", return_value=False) as ask, \
                mock.patch("subprocess.call") as call:
            c, out, err = self.run_cmd(remove.cmd, Args(yes=True), {}, [])
        self.assertFalse(ask.call_args[1]["assume_yes"])
        self.assertFalse(ask.call_args[1]["default"])
        call.assert_not_called()
        self.assertIn("did not install", err + out)

    def test_nothing(self):
        state.save({})
        with mock.patch.object(ollama, "installed", return_value=False):
            c, data, _ = self.run_json(remove.cmd, Args(json=True), {}, [])
        self.assertEqual(data["removed"], [])


if __name__ == "__main__":
    unittest.main()
