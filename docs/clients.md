# Connect an MCP client

ATK MCP is a program that your AI client starts on your own computer. These clients are supported: Claude Code, Codex CLI, Gemini CLI, OpenCode and Antigravity CLI.

> **Claude Code and Codex CLI were used with ATK MCP and a real AI Toolkit**, for one session each: the read tools, sample pictures and planning worked. No run was approved from a client yet. [What has been verified](verification.md#tests-with-two-real-clients-2026-12-25) has the details. **Gemini CLI, OpenCode and Antigravity CLI have not been tested.**
>
> Both sessions connected the server without a change to the client's settings, so the setup steps on this page were not tested. The offline tests check the entries that `atk-mcp config` prints. The other steps follow what each client documents. They can be wrong or out of date.

## Quick start

1. [Install ATK MCP](install.md), create the settings file and run `atk-mcp doctor` until it says `Ready.`
2. Print the instructions for your client:

   ```sh
   atk-mcp config claude-code
   ```

   The other names are `codex`, `gemini`, `opencode` and `antigravity`. If your settings are not in the default file, add `--config /path/to/config.env`.
3. Run the command it prints, or add the printed entry to the client's configuration file.
4. Restart the client.
5. Ask: “Use ATK to show the state of AI Toolkit and list my latest trainings.”

`atk-mcp config` only prints. The entry holds two paths, the program and its settings file. Your token and your permissions stay in the settings file.

**The name `atk` may be taken.** Codex, Gemini CLI, OpenCode and Antigravity replace an entry of that name without asking. Look at the client's list first.

## Approval

There are two locks, and you should use both:

1. **`ATK_ENABLE` in the settings file.** It is empty at first, so nothing can run, whatever the client allows. It counts for every request from every client that uses this file.
2. **Your client's own question.** Let it ask you before each `run_experiment`. That is the only tool that changes something in AI Toolkit or in caption files. Each section below shows how.

Never use an option that skips all questions. Read the plan before you say yes: the client's question shows only the plan's ID, not what it does.

## Claude Code

```sh
claude mcp add --scope user atk -- /path/to/bin/atk-mcp --config /path/to/config.env
```

Or in `~/.claude.json`:

```json
{
  "mcpServers": {
    "atk": {
      "type": "stdio",
      "command": "/path/to/bin/atk-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

- **Check:** `claude mcp get atk`, or `/mcp` in a session. In a folder you have not trusted yet it says “Not checked”.
- **Restart:** leave the session and start `claude` again.
- **Approval:** Claude Code asks for each tool until you allow it. This rule in `~/.claude/settings.json` keeps it asking for `run_experiment`, even if you allow the rest:

  ```json
  {"permissions": {"ask": ["mcp__atk__run_experiment"]}}
  ```

- **Logs:** `claude --debug-file /path/to/debug.log`
- **Remove:** `claude mcp remove atk --scope user`

## Codex CLI

```sh
codex mcp get atk    # shows an existing entry, which the next command would replace
codex mcp add atk -- /path/to/bin/atk-mcp --config /path/to/config.env
```

Or in `~/.codex/config.toml`:

```toml
[mcp_servers.atk]
command = "/path/to/bin/atk-mcp"
args = ["--config", "/path/to/config.env"]
```

- **Check:** `codex mcp get atk`, or `/mcp` in a session.
- **Restart:** leave Codex and start it again.
- **Approval:** add this to the same file:

  ```toml
  [mcp_servers.atk.tools.run_experiment]
  approval_mode = "prompt"
  ```

  `codex exec` cannot ask, so it then refuses `run_experiment`.
- **Logs:** set `log_dir` in the same file and start Codex with `RUST_LOG=debug`.
- **Remove:** `codex mcp remove atk`

## Gemini CLI

```sh
gemini mcp add -s user atk /path/to/bin/atk-mcp -- --config /path/to/config.env
```

Or in `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "atk": {
      "command": "/path/to/bin/atk-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

- **Check:** `gemini mcp list`. Servers show as “Disabled” until you trust the folder with `gemini trust`.
- **Restart:** leave Gemini CLI and start it again.
- **Approval:** Gemini CLI asks for each tool by default. To keep it asking for `run_experiment`, put this in `~/.gemini/policies/atk.toml`:

  ```toml
  [[rule]]
  mcpName = "atk"
  toolName = "run_experiment"
  decision = "ask_user"
  priority = 200
  ```

  `gemini -p` cannot ask, so it then refuses the tool.
- **Logs:** `/mcp list` in a session. A server that fails to start shows little more than “MCP issues detected”; run `doctor`.
- **Remove:** `gemini mcp remove -s user atk`. Without `-s user` it looks in the project only.

## OpenCode

```sh
opencode mcp add atk --global -- /path/to/bin/atk-mcp --config /path/to/config.env
```

Or in `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "servers": {
      "atk": {
        "type": "local",
        "command": [
          "/path/to/bin/atk-mcp",
          "--config",
          "/path/to/config.env"
        ]
      }
    }
  }
}
```

- **Check:** `opencode mcp list`. The first answer can say that no servers are configured while OpenCode is still loading; ask again after a few seconds.
- **Restart:** leave OpenCode and restart its background service with `opencode service restart`.
- **Approval:** OpenCode asks when no rule matches. The last matching rule wins, so put this one last in the same file:

  ```json
  {"permissions": [{"action": "atk_run_experiment", "resource": "*", "effect": "ask"}]}
  ```

- **Logs:** `opencode debug paths` prints the log folder.
- **Remove:** there is no command. Delete the `atk` entry from the file.

Choose your model before you start, so that you know who receives what the tools return.

## Antigravity CLI

```sh
agy mcp add atk -- /path/to/bin/atk-mcp --config /path/to/config.env
```

Or in `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "atk": {
      "command": "/path/to/bin/atk-mcp",
      "args": [
        "--config",
        "/path/to/config.env"
      ]
    }
  }
}
```

- **Check:** `agy mcp list`. It shows the entry but does not start the server.
- **Restart:** leave `agy` and start it again.
- **Approval:** it asks before each MCP tool by default. Do not add a rule that lets `atk/run_experiment` run without asking.
- **Logs:** we know of no documented place. Run `doctor` instead.
- **Remove:** `agy mcp remove atk`

## Clients in the cloud

Assistants on the web cannot use ATK MCP. It must run on the computer that runs AI Toolkit, because it reads the same files and talks to it over loopback.

## If something does not work

**No tools appear.** Run the same program with the same file yourself:

```sh
/path/to/bin/atk-mcp doctor --config /path/to/config.env
```

If it reports a problem, follow its advice and restart the client. If it says `Ready.`, check that the client's entry has the same two paths, that you restarted the client, and that you trusted the folder, if the client asks for that.

**A setting has no effect.** Restart the client. Environment variables win over the settings file, and clients pass on different ones. Keep the settings in the file.

**A plan's ID is replaced by something like “REDACTED”.** Some clients have a filter that hides text that looks like a secret. It did that to the longer IDs of earlier versions. Update ATK MCP. If it still happens, look at your filter's settings.

**“Invalid tool arguments.”** The message names the argument and what is wrong with it, for example `limit: Input should be a valid integer`.

**“This is not enabled.”** That is the normal state. The message names what to add to `ATK_ENABLE`. If the name is already there, look for a space before it.
