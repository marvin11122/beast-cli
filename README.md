# beast — headless agent CLI in C

A dependency-free C client for a local llama.cpp server. No Python, no
libraries beyond libc/POSIX: sockets, hand-written JSON handling, streaming
responses and native tool calls in one file (~2,300 lines).

Built by Marvin (HILBERTSPACESWAG), Mainz.

## What it does

- Talks to an OpenAI-compatible endpoint: `POST {base}/chat/completions`
  with streaming and native tool calls.
- Fetches dynamic tool definitions (`GET {tools}`, builtins + addons) and
  executes tools via `POST {tools}`.
- REPL on a TTY, one-shot/piped mode otherwise, `--json` for
  machine-readable results.
- Safety model: write-permission tools ask for confirmation unless
  `--yolo`; `--readonly` hides write tools from the model entirely.
- `--start-server` spawns the known local server when unreachable;
  `GET {root}/health` checks readiness.

## Build

```sh
make
```

Requires only a C compiler and POSIX headers.

## Configuration

Defaults are compiled in (base URL `http://127.0.0.1:8080/v1`, local model
and server paths). Override them for your machine before publishing or
deploying; no model files are included in this repo.

## Honest status

- Personal working tool, published for review. Used daily against the
  author's modded llama.cpp server on Debian.
- JSON parsing is hand-written and targeted at this API shape; it is not a
  general JSON library.
- No TLS: intended for localhost. Do not expose it to untrusted networks.
- No benchmark claims. Next steps: config file instead of compiled-in
  paths, tests for the JSON string codec, fuzzing the stream parser.

## License

MIT.
