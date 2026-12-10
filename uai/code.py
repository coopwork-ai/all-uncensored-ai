"""uai code [claude|codex|opencode]: start a coding agent on your local model via `ollama launch`.

Syntax (Ollama docs, CLI reference): `ollama launch <integration> --model <model> [-- <agent args>]`.
`ollama launch` needs Ollama 0.15 or newer. Coding agents want at least 64K context.

`--mcp name=url` connects an MCP server for this session only, without touching the agent's own
settings: Claude Code gets `--mcp-config`, Codex gets `-c mcp_servers.<name>.url=...` (both after
the `--` that ollama launch passes through), and OpenCode gets `OPENCODE_CONFIG`, a file in uai's
folder that OpenCode merges with its other config. OpenCode takes no extra arguments here, because
`ollama launch` skips its context sizing for OpenCode when arguments are passed.
"""

import ipaddress
import json
import os
import re
import shutil
import subprocess
import urllib.parse

from uai import fit, modelfile, ollama, state, ui, update

TOOLS = {"claude": "Claude Code", "codex": "Codex", "opencode": "OpenCode"}
TOOL_ORDER = ["claude", "codex", "opencode"]
RECOMMENDED_CTX = 65536
CONTEXT_DOC = "https://docs.ollama.com/context-length"
INSTALL_HINTS = {
    "claude": "ollama launch offers to install Claude Code if it is missing.",
    "codex": "Install Codex first: npm install -g @openai/codex",
    "opencode": "Install OpenCode first: curl -fsSL https://opencode.ai/install | bash "
                "(Windows: npm install -g opencode-ai)",
}


MCP_HELP = ("connect an MCP server for this session only, as name=url (or just the url); "
            "repeat it for more servers")
OPENCODE_MCP_FILE = "opencode-mcp.json"


def add_arguments(p):
    p.add_argument("tool", nargs="?", choices=TOOL_ORDER, default=None, help="coding agent to start")
    p.add_argument("--model", dest="model", default=None, help="Ollama model (default: my-ai)")
    p.add_argument("--mcp", action="append", default=None, metavar="NAME=URL", help=MCP_HELP)


def launch_argv(exe, tool, model, extra=None):
    argv = [exe or "ollama", "launch", tool, "--model", model]
    if extra:
        argv += ["--"] + list(extra)
    return argv


def _is_local(host):
    """localhost, a loopback or a private network address (a server on this computer or this LAN)."""
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def parse_mcp(values):
    """`--mcp` values -> [{"name", "url"}]. Each value is `name=url` or a bare url, whose name is
    then the first part of its host (`https://coopwork.ai/mcp` -> `coopwork`). Raises ValueError."""
    servers = []
    for raw in values or []:
        raw = str(raw).strip()
        name, sep, url = raw.partition("=")
        if not sep or "://" in name:
            name, url = "", raw
        url = url.strip()
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme not in ("http", "https") or not host:
            raise ValueError("--mcp needs an http or https address, like coop=https://coopwork.ai/mcp "
                             "(got %r)" % raw)
        if not name.strip():
            label = host.split(".")[0]
            name = label if re.match(r"[A-Za-z]", label) and not _is_ip(host) else "mcp"
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", name.strip()).strip("-")[:40] or "mcp"
        if any(sv["name"] == name for sv in servers):
            raise ValueError("Two MCP servers are named %s. Give each its own name: name=url." % name)
        servers.append({"name": name, "url": url})
    return servers


def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def mcp_warnings(servers):
    out = []
    for sv in servers:
        parts = urllib.parse.urlsplit(sv["url"])
        if parts.scheme == "http" and not _is_local(parts.hostname or ""):
            out.append("%s uses plain http to another network, so what the agent sends it is not "
                       "encrypted. Use https." % sv["name"])
    if servers:
        out.append("Your model still runs on this computer, but whatever the agent sends to an MCP "
                   "server leaves it. Run the server yourself to keep it all in your network.")
    return out


def mcp_launch(tool, servers, home=None):
    """What `ollama launch` needs for these MCP servers: (extra agent args, extra env)."""
    if not servers:
        return [], {}
    if tool == "claude":
        cfg = {"mcpServers": {sv["name"]: {"type": "http", "url": sv["url"]} for sv in servers}}
        return ["--mcp-config", json.dumps(cfg, separators=(",", ":"))], {}
    if tool == "codex":
        extra = []
        for sv in servers:
            extra += ["-c", "mcp_servers.%s.url=%s" % (sv["name"], json.dumps(sv["url"]))]
        return extra, {}
    # opencode: a config file of our own that OpenCode merges with its others
    folder = home or state.HOME
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / OPENCODE_MCP_FILE
    cfg = {"$schema": "https://opencode.ai/config.json",
           "mcp": {sv["name"]: {"type": "remote", "url": sv["url"], "enabled": True} for sv in servers}}
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return [], {"OPENCODE_CONFIG": str(path)}


def _size_of_installed(st, models):
    info = (st or {}).get("model")
    if isinstance(info, dict) and info.get("size_gb"):
        try:
            return float(info["size_gb"])
        except (TypeError, ValueError):
            pass
    m, ref = update.installed_model(st, models or [])
    quant = update.quant_of_ref(ref)
    quants = ollama.mattr(m, "quants") or {}
    if quant and quant in quants:
        try:
            return float(quants[quant])
        except (TypeError, ValueError):
            return None
    return None


def context_check(hw, st, models):
    """What context my-ai has and whether memory can hold the 64K coding agents want."""
    my = (st or {}).get("my_ai") or {}
    num_ctx = my.get("num_ctx")
    size = _size_of_installed(st, models)
    budget = (hw or {}).get("budget_gb")
    max_ctx = None
    if size is not None and budget:
        try:
            max_ctx = int(fit.num_ctx_for(budget, size))
        except Exception:
            max_ctx = None
    if max_ctx is not None:
        holds = max_ctx >= RECOMMENDED_CTX
    elif num_ctx:
        holds = int(num_ctx) >= RECOMMENDED_CTX
    else:
        holds = None
    return {"num_ctx": num_ctx, "max_ctx": max_ctx, "recommended": RECOMMENDED_CTX, "holds_64k": holds}


def _choose_tool(js):
    if js:
        return None
    ui.info("Which coding agent?")
    for i, t in enumerate(TOOL_ORDER, 1):
        ui.info("  %d) %s" % (i, TOOLS[t]))
    ans = (ui.ask("Pick 1, 2 or 3: ") or "").strip().lower()
    if ans in TOOLS:
        return ans
    if ans.isdigit() and 1 <= int(ans) <= len(TOOL_ORDER):
        return TOOL_ORDER[int(ans) - 1]
    return None


def cmd(args, hw, models):
    js = ollama.is_json(args)
    tool = ollama.as_text(ollama.opt(args, "tool", "agent", "target", "app"))
    tool = tool.lower() if tool else _choose_tool(js)
    if tool not in TOOLS:
        return ollama.fail(js, "usage: uai code [claude|codex|opencode]", 2)
    model = ollama.as_text(ollama.opt(args, "model")) or modelfile.MY_AI
    mcp_values = ollama.opt(args, "mcp")
    if isinstance(mcp_values, str):
        mcp_values = [mcp_values]
    try:
        servers = parse_mcp(mcp_values)
    except ValueError as e:
        return ollama.fail(js, str(e), 2)
    if servers and tool == "opencode" and os.environ.get("OPENCODE_CONFIG"):
        return ollama.fail(js, "OPENCODE_CONFIG is already set, so uai cannot add MCP servers to "
                               "OpenCode. Add them to that file instead.", 2)

    if not ollama.installed():
        return ollama.fail(js, "Ollama is not installed. Run uai first.")
    ver = ollama.version()
    if not ollama.version_at_least(ver, ollama.LAUNCH_MIN_VERSION):
        hint = ollama.update_hint()
        return ollama.fail(js, "`ollama launch` needs Ollama 0.15 or newer (you have %s). %s" % (ver or "unknown", hint),
                           ollama_version=ver, update_hint=hint)
    if not ollama.start_server():
        return ollama.fail(js, "Ollama is not running and could not be started.")
    name = ollama.local_name(model)
    if not name:
        return ollama.fail(js, "%s is not installed yet. Run uai first." % model)

    st = ollama._load_state()
    warnings = []
    ctx = context_check(hw, st, models) if model == modelfile.MY_AI else \
        {"num_ctx": None, "max_ctx": None, "recommended": RECOMMENDED_CTX, "holds_64k": None}
    if ctx["holds_64k"] is False:
        warnings.append("Coding agents want at least 64K tokens of context (%s). With this model your memory "
                        "holds about %s tokens, so the agent can lose track in bigger tasks. A smaller model "
                        "leaves more room." % (CONTEXT_DOC, ctx["max_ctx"] or ctx["num_ctx"]))
    caps = ollama.show(name).get("capabilities")
    if isinstance(caps, list) and caps and "tools" not in caps:
        warnings.append("%s does not list tool calling, so %s may not be able to edit files or run commands."
                        % (model, TOOLS[tool]))
    if not shutil.which(tool):
        warnings.append(INSTALL_HINTS[tool])
    warnings += mcp_warnings(servers)
    extra, env = mcp_launch(tool, servers)
    argv = launch_argv(ollama.exe(), tool, name, extra)
    shown = " ".join(["%s=%s" % kv for kv in env.items()] + ["ollama"] + argv[1:])

    if js:
        out = {"ok": True, "tool": tool, "model": name, "ollama_version": ver, "context": ctx,
               "warnings": warnings, "command": ["ollama"] + argv[1:]}
        if servers:
            out["mcp"] = servers
            out["env"] = env
        ui.print_json(out)
        return 0

    ui.info("Recommended context for coding agents: 64K tokens (65536).")
    # memory holds 64K but my-ai was built smaller: offer to rebuild it
    my = st.get("my_ai") or {}
    if ctx["holds_64k"] and my.get("ref") and int(my.get("num_ctx") or 0) < RECOMMENDED_CTX:
        if ui.ask_yes_no("Rebuild my-ai with 64K context for coding?", default=True,
                         assume_yes=ollama.is_yes(args)):
            if modelfile.create_my_ai(my["ref"], RECOMMENDED_CTX):
                ui.ok("my-ai now has 64K context.")
    for w in warnings:
        ui.warn(w)
    for sv in servers:
        ui.info("MCP server for this session: %s (%s)" % (sv["name"], sv["url"]))
    ui.info("Starting: %s" % shown)
    try:
        return ui.run_interactive(argv, env=dict(os.environ, **env) if env else None)
    except KeyboardInterrupt:
        return 0
    except (OSError, subprocess.SubprocessError) as e:
        return ollama.fail(False, "Could not run ollama launch: %s" % e)
