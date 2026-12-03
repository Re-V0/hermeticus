<p align="center"><img src="assets/logo.svg" width="220" alt="Hermeticus"></p>

# Hermeticus

A lightweight terminal coding agent, made mainly for local models.

OpenCode annoyed me. It felt big, and with a local model you pay for that: the whole prompt has to be read before the first word comes out. So I made my own harness, with a short prompt, eight tools and actual sandboxing.

I haven't benchmarked it against other agents, so I'm not claiming it's faster or better. It's light and it does what I made it for. If that's what you want, use it.

Supports [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://ollama.com) and other OpenAI-compatible endpoints (with limited functionality).

![Starting a model server in a narrow terminal](assets/screenshots/start.png)

![A session: the model at work, with the sidebar](assets/screenshots/session.png)

## Features

- Minimal system prompt (~700 characters) and eight tools.
- Prompt cache reuse, including between sessions.
- The agent stays in the project directory, its shell runs in bubblewrap (Linux) or sandbox-exec (macOS).
- Build, auto-accept edits and read-only planning modes.
- File editing, searching and shell execution.
- Diagnostics after edits from a language server (clangd, pyright, rust-analyzer, gopls, …) where one is installed, otherwise syntax checks.
- Session persistence and context compaction.
- Undo, git diff and commit integration.
- Context, token, GPU memory and energy usage statistics.
- Model server management and benchmarking.
- Image attachments for multimodal models.
- Custom commands, hooks and themes.
- Works inside [Zed](https://zed.dev)'s agent panel (Agent Client Protocol).

## Requirements

- Linux or macOS
- Python >= 3.11
- Bubblewrap on Linux (macOS has sandbox-exec built in)
- A model with tool calling support
- llama-server, Ollama or a compatible API endpoint

Optional: `ripgrep`, Nerd Font, `wl-clipboard` or `xclip`.

Without bubblewrap, shell execution is disabled.

I use Hermeticus on Linux; macOS and FreeBSD I only test in CI. FreeBSD works without shell execution. Windows is not supported.

## Installation

Packages for Arch Linux, Debian and Ubuntu, Fedora, FreeBSD and macOS are on the [releases page](https://github.com/Re-V0/hermeticus/releases). Apart from the Arch one, they bring their own Python libraries and need only Python 3.11 or newer.

```sh
sudo pacman -U hermeticus-*-any.pkg.tar.zst      # Arch Linux
sudo apt install ./hermeticus_*_all.deb          # Debian, Ubuntu
sudo dnf install ./hermeticus-*.noarch.rpm       # Fedora
sudo pkg add hermeticus-*-freebsd*.pkg           # FreeBSD
tar -xzf hermeticus-*-macos.tar.gz               # macOS: then run bin/hermeticus
```

From source, using [uv](https://docs.astral.sh/uv/):

```sh
uv tool install .
```

Arch Linux, from source:

```sh
./packaging/arch/build.sh --nocheck
sudo pacman -U packaging/arch/hermeticus-*.pkg.tar.zst
```

## Usage

```sh
hermeticus ~/code/project
```

Or simply run `hermeticus` inside your project directory.

Hermeticus detects running local model servers. `/setup` can find local GGUF models and configure llama-server, including context size and memory requirements.

When no server runs, Hermeticus shows a menu of your profiles (and the models of a running Ollama), best first: the one you used last, then what fits in the free memory, then the fastest one measured by `/bench`. If it fits, it starts by itself after 5 seconds (`server_pick_seconds`); any key stops the countdown. With a single profile that fits there is no menu at all. `server_autostart` changes that: `ask` (menu, no countdown), `always` (the best one, no menu) or `never`. In Zed the default profile wakes up with your first message. Nothing is ever downloaded.

### CLI

```sh
hermeticus . -p "Explain main.py"
hermeticus . -c
hermeticus . --plan
```

### Commands

| Command    | Function                          |
| ---------- | --------------------------------- |
| `/setup`   | Configure a local model server    |
| `/model`   | Switch model                      |
| `/server`  | Manage model servers              |
| `/ctx`     | Change context size               |
| `/context` | Context usage                     |
| `/usage`   | Session statistics                |
| `/bench`   | Benchmark server configurations   |
| `/undo`    | Revert last turn                  |
| `/diff`    | Show changes                      |
| `/commit`  | Generate and confirm a git commit |
| `/resume`  | Resume a session                  |
| `/cd`      | Change project                    |
| `/add-dir` | Add a read-only directory         |
| `/help`    | Everything else                   |

Commands with choices (`/approve`, `/sandbox`, `/server`, `/ctx`, `/bench`, `/effort`, `/theme`) open a menu when typed alone.

Custom commands can be defined as Markdown files in `.hermeticus/commands/`.

### Zed

`/zed` (or `hermeticus zed [DIR]` from a shell) opens the project in Zed, with Hermeticus already added to Zed's agents: in the agent panel, `+` then Hermeticus. `/zed FILE:LINE` opens a file too. Zed's other settings and comments stay as they are; a copy of the file is kept next to it.

The entry it adds to Zed's `settings.json`:

```json
"agent_servers": {
  "Hermeticus": {
    "type": "custom",
    "command": "hermeticus",
    "args": ["acp"],
    "env": {}
  }
}
```

It works on the project Zed has open, in the same sandbox, with the same settings and server profiles. Zed shows the messages, the tool calls with their diffs and the task list, and asks for the approvals. The modes (ask, accept edits, plan, auto) are in Zed's mode menu. Hermeticus's commands are in Zed's `/` menu (`/undo`, `/compact`, `/context`, `/diff`, `/effort`, your own commands, …), and a thread reopened from Zed's history continues where it stopped, with its prompt cache.

## Sandboxing

I wanted the agent to work on a project, not have unrestricted access to my entire filesystem.

- File operations are restricted to the project directory.
- Shell commands run inside bubblewrap on Linux and sandbox-exec on macOS. On macOS the shell sees the system and the developer tools, but not `/Users`, `/Volumes` or the shared temp directories, and gets a private home and temp directory of its own.
- Network access is disabled by default.
- Environment variables are cleared, except for a short list such as `PATH` and `LANG`.
- Additional directories and toolchains can be mounted read-only.
- `.git` is read-only unless explicitly permitted, nested repositories included; a repository the agent creates inside the project is removed again.
- No unrestricted execution mode.

The sandbox is not an absolute security guarantee. System directories such as `/etc` and `/sys` remain readable. Hermeticus itself and the model server run outside the sandbox.

## Configuration

`~/.config/hermeticus/config.toml`

```toml
url = "http://127.0.0.1:8080"
approve = "ask"
sandbox = "strict"
effort = "low"
auto_compact = 0.80
server_autostart = "ask"
theme = "native"
```

Full configuration is available in [config.py](src/hermeticus/config.py).

Server profiles are stored in `~/.config/hermeticus/servers.toml`.

API keys can be passed using `HERMETICUS_API_KEY`.

## Data and privacy

```
~/.config/hermeticus/
~/.local/share/hermeticus/
~/.local/state/hermeticus/
```

Sessions, statistics and prompt caches are stored locally and unencrypted. Saved caches can take several GB of disk space.

Hermeticus itself communicates only with the model server, and checks local ports (8080-8090, 11434) to find one. No telemetry, update checks or automatic downloads.

## Limitations

- Ollama doesn't expose the tokenizer and cache interfaces required for some features.
- Intel GPU statistics are implemented but untested on actual hardware.
- Developed on Arch Linux. Other distributions haven't been properly tested.
- It's made for my own setup first.

## Tests

```sh
uv run pytest
```

No actual model required.

## Support

[buymeacoffee.com/re_v0](https://buymeacoffee.com/re_v0)

## License

[MPL-2.0](LICENSE).

Copyright (c) 2026 re-v0.
