# Install ATK MCP

You need Python 3.11 or newer, AI Toolkit's web UI on the same computer, and [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io). No GPU packages are installed.

ATK MCP is made for Linux and macOS. Windows is untested, and `doctor` says so there. So far it was tested on Linux only: see [what has been verified](verification.md).

> **Never install `atk-mcp` by its bare name.** The project is private and has no public package. Anyone could register that name. Always give the repository's address with a commit, or a file.

## Install

The commands below pin one exact commit, so that they always install the same code. They install version 0.4.0.

Git does the login. Never put a token in the address, because it would stay in your shell history.

```sh
# with an SSH key on GitHub
uv tool install "atk-mcp @ git+ssh://git@github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"

# with the GitHub CLI, after: gh auth login, then gh auth setup-git
uv tool install "atk-mcp @ git+https://github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"

# with pipx instead of uv
pipx install "git+ssh://git@github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"

# from a wheel file that somebody built for you with: uv build
uv tool install "/path/to/atk_mcp-0.4.0-py3-none-any.whl"
```

If the command is not found afterwards, run `uv tool update-shell` or `pipx ensurepath` and open a new terminal.

## Settings

The settings are in one text file:

| System | File |
|---|---|
| Linux | `~/.config/atk-mcp/config.env` (or under `$XDG_CONFIG_HOME`, if that is an absolute path) |
| macOS | `~/Library/Application Support/atk-mcp/config.env` |

On Linux, this creates it and keeps a file that is already there:

```sh
case ${XDG_CONFIG_HOME:-} in /*) base=$XDG_CONFIG_HOME ;; *) base=$HOME/.config ;; esac
f="$base/atk-mcp/config.env"
(umask 077; mkdir -p "${f%/*}"; touch "$f")
chmod 600 "$f"
```

Write one `NAME=value` per line:

```dotenv
ATK_URL=http://127.0.0.1:8675
ATK_TOKEN=
ATK_ENABLE=
ATK_STATE=
ATK_SCORE_PYTHON=
ATK_SCORE_SOURCE=
ATK_SCORE_MODELS=
```

| Name | Meaning |
|---|---|
| `ATK_URL` | The address of AI Toolkit's web UI. Only this computer is allowed: `127.0.0.1`, `localhost` or `[::1]`, with `http`. The default is `http://127.0.0.1:8675`. |
| `ATK_TOKEN` | Only needed if you started AI Toolkit with `AI_TOOLKIT_AUTH`. Use the same value. It is not your Hugging Face token. |
| `ATK_ENABLE` | What ATK MCP may do. Empty means look and plan only. The names are `train_create`, `train_start`, `train_save`, `train_stop` and `captions`, separated by commas **without spaces**. A name with a space before it is ignored. [What each one allows](reference.md#permissions). |
| `ATK_STATE` | The folder for plans and records, as an absolute path. Empty means `~/.local/state/atk-mcp`. |
| `ATK_SCORE_PYTHON`, `ATK_SCORE_SOURCE`, `ATK_SCORE_MODELS` | Only for `score_samples`: see [likeness scores](#likeness-scores-optional). Empty means that this tool is off. |

Restart your client after a change.

Environment variables win over the file, even empty ones. Another file can be named with `--config PATH` or the variable `ATK_CONFIG`; it must exist, and the path must be absolute. A `.env` in the folder where the client starts is ignored, because somebody else may have written it. Only the `.env` of a source checkout is read, when the command runs there.

## Check it

```sh
atk-mcp --version
atk-mcp doctor          # add --json for scripts
```

`doctor` checks the settings file, the permissions you gave, the state folder, AI Toolkit's address, the token, AI Toolkit's folders and the files for likeness scores. It only reads. Its report has no token. The only path in it is that of the settings file.

| Exit code | Meaning |
|---|---|
| 0 | No failure. There may be warnings |
| 2 | Wrong command-line arguments |
| 3 | A problem with the settings or with a folder, also with AI Toolkit's own folders |
| 4 | AI Toolkit did not answer, or something else answers at that address |
| 5 | AI Toolkit wants a token, or refused the one in `ATK_TOKEN` |

With several failures you get the lowest code.

### A new AI Toolkit

AI Toolkit has a training folder, for its results, and a datasets folder, for your pictures. A new installation may not have made them yet. `doctor` then says `AI Toolkit's folder cannot be read here` and ends with exit code 3. Nothing is broken.

- **Datasets folder:** AI Toolkit makes it when you open the Datasets page of its web UI.
- **Training folder:** AI Toolkit makes it when a first training starts. You can also make it yourself: its path is in the Settings of the web UI.

Until then, `get_status`, `list_jobs` and `list_models` work. `list_datasets` needs the datasets folder. `plan_new_training`, `plan_job_action`, `list_checkpoints` and `view_samples` need the training folder; a new training also needs a dataset.

`doctor` gives the same message when a folder exists and you may not read it, when its path in AI Toolkit's settings is not absolute, or when AI Toolkit runs in a container and sees other paths.

Then [connect your client](clients.md).

## Likeness scores (optional)

`score_samples` compares the faces in a job's samples with the training pictures. ATK MCP has no face packages. It starts a small helper with another Python that you already have, and the helper uses the scoring code of [KikoTools](https://github.com/ComfyAssets/ComfyUI-KikoTools), the same as the Kiko Likeness Score node. All three settings are needed, as absolute paths:

| Name | Meaning |
|---|---|
| `ATK_SCORE_PYTHON` | The Python program to use, for example the one in ComfyUI's virtual environment. It needs the packages of the node: `torch`, `numpy`, `pillow`, `safetensors`, `onnxruntime`, OpenCV, and whatever else KikoTools itself loads. |
| `ATK_SCORE_SOURCE` | Your KikoTools folder, version 1.12.0 or newer: the one that holds `kikotools`. |
| `ATK_SCORE_MODELS` | The folder with `det_10g.onnx` and `adaface_vit_base_webface4m.safetensors`. The node keeps them in ComfyUI's `models/face_identity`. |

**The two face models are for non-commercial research use only.** You install them yourself, for example by running the node once. ATK MCP never ships or downloads them.

The settings name code that ATK MCP runs with your rights, so name only folders that you trust. The scoring uses the CPU, so a training can go on. `doctor` has a line `scoring` that says whether the files are there. It does not start the helper.

## Update, go back, remove

To update or go back, install the other commit over the current one. Restart your client afterwards.

```sh
uv tool install --force "atk-mcp @ git+ssh://git@github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"
pipx install --force "git+ssh://git@github.com/ComfyAssets/atk-mcp@de081a0ff0e7981f67c599d3dfa183d76546c354"
```

To remove it, first remove `atk` from your client, then run:

```sh
uv tool uninstall atk-mcp     # or: pipx uninstall atk-mcp
```

Your settings file and the state folder stay. Delete them yourself if you no longer want them. The state folder holds the plans you made, with their sample prompts and folder paths, also plans that have expired.
