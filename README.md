# ATK MCP

Let your AI assistant work with [AI Toolkit](https://github.com/ostris/ai-toolkit): look at LoRA trainings, set up a new one, and start, save, sample or stop it. You approve each plan before it runs.

ATK MCP is a local [MCP](https://modelcontextprotocol.io) server. It runs on the same computer as AI Toolkit's web UI, talks to it over loopback only, and installs no GPU packages.

**Nothing runs until you allow it.** A new installation can only look and plan. You switch on each kind of work yourself.

> **Version 0.4.0 is new.** It has been used with one real AI Toolkit on Linux, for a few trainings. Claude Code and Codex have looked and planned with it, but not yet run a plan. [What has been verified](docs/verification.md) has the details.

## Quick start

You need a running AI Toolkit web UI, Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and access to the private repository. These commands are for Linux. The [installation guide](docs/install.md) also covers macOS and pipx.

### 1. Install

Both commands install version 0.4.0. The long code pins the exact version, so the command always installs the same thing. If the command is not found afterwards, run `uv tool update-shell` and open a new terminal.

With an SSH key on GitHub:

```sh
uv tool install "atk-mcp @ git+ssh://git@github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"
```

With the GitHub CLI (run `gh auth login` and `gh auth setup-git` once):

```sh
uv tool install "atk-mcp @ git+https://github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"
```

If the command is not found afterwards, run `uv tool update-shell` and open a new terminal.

> **Do not run `uv tool install atk-mcp` or `pip install atk-mcp`.** There is no public package, and somebody else could take that name.

### 2. Add your settings

```sh
mkdir -p ~/.config/atk-mcp
touch ~/.config/atk-mcp/config.env
chmod 600 ~/.config/atk-mcp/config.env
```

Put this in `~/.config/atk-mcp/config.env`:

```dotenv
ATK_URL=http://127.0.0.1:8675
# Only if you started AI Toolkit with AI_TOOLKIT_AUTH: the same value.
ATK_TOKEN=
# Empty: look and plan only.
ATK_ENABLE=
```

Check it. `doctor` says `Ready.` or tells you what to fix:

```sh
atk-mcp doctor
```

On a new AI Toolkit it can fail because a folder does not exist yet. [Here is what to do](docs/install.md#a-new-ai-toolkit).

### 3. Connect your client

**Claude Code**

```sh
claude mcp add --scope user atk -- "$(command -v atk-mcp)" --config "$HOME/.config/atk-mcp/config.env"
```

**Codex CLI**

```sh
codex mcp add atk -- "$(command -v atk-mcp)" --config "$HOME/.config/atk-mcp/config.env"
```

**Gemini CLI**

```sh
gemini mcp add -s user atk "$(command -v atk-mcp)" -- --config "$HOME/.config/atk-mcp/config.env"
```

**OpenCode**

```sh
opencode mcp add atk --global -- "$(command -v atk-mcp)" --config "$HOME/.config/atk-mcp/config.env"
```

**Antigravity CLI**

```sh
agy mcp add atk -- "$(command -v atk-mcp)" --config "$HOME/.config/atk-mcp/config.env"
```

All except Claude Code replace an existing entry named `atk` without asking. Then restart the client. Only Claude Code and Codex have been tested with ATK MCP so far. The [client guide](docs/clients.md) shows how to make each one ask you before it runs a plan.

### 4. Try it

> Use ATK to show the state of AI Toolkit and list my latest trainings.

## Things to ask

- “Which checkpoints of my last training still exist?”
- “Show the samples of this job at the start, in the middle and at the end.”
- “Plan a new training for my new dataset with the recipe of my last job. Do not run it.”
- “Did this training run into errors?”
- “Score the samples of my last training against its training pictures, and show me the best steps.” (needs an [optional set-up](docs/install.md#likeness-scores-optional))
- “Is my last training better than the one before? Compare their samples and tell me what changed.” (needs the same set-up)
- “Check the captions of my dataset. Is the trigger in all of them, and which words are in nearly every caption?”
- “Plan to remove ‘red hat’ from the captions, and show me the text before and after.”
- “How many steps would I lose if I stopped this job now?”

## Allow it to do more

Add names to `ATK_ENABLE`, separated by commas and without spaces, and restart your client.

| Name | What it allows |
|---|---|
| `train_create` | Add a new training. This does not start it. |
| `train_start` | Start a training, or continue one |
| `train_save` | Ask a running training to save a checkpoint or make samples now |
| `train_stop` | Stop a running training. By default it saves first |
| `captions` | Change the caption files of a dataset, or undo such a change. A backup is made first |

For example, `ATK_ENABLE=train_create,train_start`. Every action still starts as a plan, and `run_experiment` runs a plan once. Set your client to [ask before `run_experiment`](docs/clients.md#approval).

**A stop loses the steps since the last save, unless the plan saves first.** Plans save first unless you ask for something else. Then only the few steps after that save are lost, because the training goes on while the save is checked.

## Good to know

- **Pictures and text can leave your computer.** What a tool returns goes to your AI client, and usually to the company that runs its model. `view_samples` returns pictures. Prompts, captions and trigger words come only when they are asked for.
- **You judge the samples by eye.** `score_samples` can add likeness scores after an optional set-up. A score is a hint, not a verdict.
- **It never deletes a job, a checkpoint or a picture** and never changes AI Toolkit's settings. Undoing a caption edit removes only captions that the edit had made. AI Toolkit itself deletes old checkpoints while it trains; [the reference explains it](docs/reference.md#old-checkpoints).

## Update or remove

To update, run the install command with the new commit and `--force` after `uv tool install`, then restart your client. To remove it, first remove `atk` from your client, then run:

```sh
uv tool uninstall atk-mcp
```

## Documentation

| Page | What it covers |
|---|---|
| [Installation](docs/install.md) | Install methods, settings, `doctor` and updates |
| [Clients](docs/clients.md) | Each client, approval and troubleshooting |
| [Tool reference](docs/reference.md) | Every tool, permission and limit |
| [What has been verified](docs/verification.md) | What was tested, and what was not |
| [Changelog](CHANGELOG.md) | What changed |

## Develop

In a checkout of the repository:

```sh
uv sync --locked
uv run --locked atk-mcp --version
uv run --locked python scripts/run_tests.py
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python scripts/check_package.py   # builds and installs the package; needs the network
```

The tests are synthetic. They need no AI Toolkit and no GPU. For your own settings, copy [.env.example](.env.example) to `.env` and run `chmod 600 .env`. The file is read only when the command starts in the checkout. [PLAN.md](PLAN.md#resume-here) holds the state of the work.

ATK MCP is under the [MIT License](LICENSE). Some files come from other projects under their own terms: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The face models that `score_samples` can use are not part of ATK MCP and have their own, non-commercial terms.
