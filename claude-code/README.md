# NeatMem Plugin for Claude Code

Use a self-hosted [NeatMem](https://github.com/kanhaoning/NeatMem) server as the long-term memory backend for [Claude Code](https://claude.com/claude-code).

Extraction, deduplication and retrieval all run in the NeatMem server; the plugin only delivers session content to it and brings relevant memories back.

## Prerequisites

A running NeatMem server (default `http://localhost:8790`):

```bash
pip install neatmem   # or run from source
neatmem serve
curl http://localhost:8790/v1/ping/   # → {"status":"ok",...}
```

See the [main repo](https://github.com/kanhaoning/NeatMem) for server setup (LLM/embedder configuration).

## Install

```bash
claude plugin marketplace add kanhaoning/NeatMem
claude plugin install neatmem@neatmem
```

The interactive `/plugin` menu performs the same two steps. Plugins load at session start, so open a new session after installing.

Manage with `claude plugin update neatmem` / `uninstall neatmem` / `marketplace remove neatmem`. Updates apply on the next session.

## Configuration

Defaults work out of the box (server `localhost:8790`, your OS account as user). Adjust in the `/plugin` configuration page for the plugin, or via environment variables in `~/.claude/settings.json` (environment wins over form values):

```json
{
  "env": {
    "NEATMEM_API_URL": "http://localhost:8790"
  }
}
```

| Option | Environment | Default | Description |
|---|---|---|---|
| `api_url` | `NEATMEM_API_URL` | `http://127.0.0.1:8790` | NeatMem server URL |
| `api_key` | `NEATMEM_API_KEY` | empty | Only when the server sits behind an authenticating proxy; form values are stored in the system credential store |
| `user_id` | `NEATMEM_USER_ID` | OS account | Stable ID to share memories across machines |
| `search_scope` | — | `repo` | `repo`: repository-shared plus your own memories; `mine`: only yours |
| `top_k` | `NEATMEM_CODE_USER_SEARCH_TOP_K` | unset (use server default) | Optional maximum number of memories for automatic prompt and manual searches |
| `max_context_chars` | — | 4000 | Max injected memory characters per search |
| `recall_banner` | `NEATMEM_CODE_RECALL_BANNER` | `true` | Show a short notice in the conversation whenever memories are injected (set to `false`/`0` to hide it) |
| — | `NEATMEM_CODE_MIDTASK_REMINDER_ENABLED` | unset (off) | Enable mid-task injections: during long tool runs, search and inject relevant memories roughly every `MIDTASK_REMINDER_TOKENS` of new context |
| — | `NEATMEM_CODE_MIDTASK_REMINDER_TOKENS` | 8192 | How much new context (estimated tokens) accumulates between mid-task injections |
| — | `NEATMEM_CODE_MIDTASK_REMINDER_SEARCH_TOP_K` | 3 | Max memories per mid-task injection |
| — | `NEATMEM_CODE_MIDTASK_REMINDER_RECALL_THRESHOLD` | unset (no gate) | Minimum relevance score (0–1) a mid-task hit must clear to be injected, e.g. `0.5`; unset keeps every search hit |
| — | `NEATMEM_CODE_RECENT_MEMORY_DELAY_SECONDS` | 1800 | Local override for the server policy below |
| — | `NEATMEM_CODE_SEARCH_TIMEOUT` | 5 | HTTP timeout (seconds) for automatic prompt-search calls |
| — | `NEATMEM_CODE_PER_TURN_FORWARD` | unset | Emergency kill-switch: `0` force-disables per-turn forwarding even when the server policy enables it |

The server's `SEARCH_TOP_K` (default 20) applies when no user-search override is set. Explicit values are forwarded unchanged, without a 20-item cap or 2× multiplier. `NEATMEM_CODE_TOP_K` and `NEATMEM_CODE_MIDTASK_REMINDER_TOP_K` remain supported as compatibility aliases for the renamed settings above.

`NEATMEM_ENABLED=0 claude` disables capture and injection for a single session (MCP tools stay available). `/neatmem:pause` disables persistently across sessions until `/neatmem:unpause`.

Auto-injection behavior (when to inject, minimum prompt length, recent-memory delay) is configured on the server (`INJECT_TIMING`, `MIN_QUERY_CHARS`, `RECENT_MEMORY_DELAY_SECONDS`); all clients apply it when a session starts. The delay keeps memories produced by the current session out of automatic injection for their first 30 minutes — their content is still in the conversation, so injecting them adds nothing. Memories from before the last compact are exempt (compaction dropped them from context), and explicit search (`/neatmem:search`, MCP) is never delayed.

## How it works

- **Write**: hooks capture prompts, tool results and responses into a local queue. When the server policy `PER_TURN_FORWARD` is on, each turn's new messages are also POSTed to the server as they happen (the local queue stays as the fallback if a send fails). The server extracts memories in batches; extraction is also forced when the session ends and before context compaction, so the next session can already search them.
- **Recall**: every user prompt triggers a search and injects the hits as context (messages shorter than `MIN_QUERY_CHARS` are skipped). Each injected memory ends with a trailing metadata envelope — its event date plus, when it was learnt on a non-main branch, the branch name: `… [2026-10-07 · branch feat/x]` (`[date unknown]` when the memory carries no timestamp). Claude uses the date to weigh fresh memories against stale ones. Claude can also search at any time through the `search_memories` MCP tool or `/neatmem:search`.
- **Mid-task reminders** (opt-in): during long tool runs with no user messages (a long autonomous task), the plugin watches how much new context accumulates and searches again roughly every 8192 estimated tokens, injecting memories that became relevant only after the task started. Off by default; enable with `NEATMEM_CODE_MIDTASK_REMINDER_ENABLED=1`. To keep weak matches out, set `NEATMEM_CODE_MIDTASK_REMINDER_RECALL_THRESHOLD` (0–1, e.g. `0.5`) so only hits above the bar are injected. A memory is never injected twice in one session, and memories the current session just produced are held back by the same recent-memory delay as prompt-time injection.
- **Seeing what was recalled**: injected memories go straight to the model and are not shown in the interface by default, so the plugin prints a short notice right below your prompt whenever memories were injected (disable with `recall_banner=false`). Each notice line ends with the memory's event date (` · 2026-10-07`), and `/neatmem:recall` shows the same date alongside the full text and score of every injected memory.
- **Scope**: memories are tagged with your user ID, the repository, and the session. Default search covers the current repository's shared memories plus your own.

## Commands

| Command | Description |
|---|---|
| `/neatmem:search` | Search memories interactively |
| `/neatmem:status` | Show capture state, scope, server reachability and flush counts |
| `/neatmem:resume` | Summarize memories relevant to the current task |
| `/neatmem:pause` | Stop capturing and injecting (persists across sessions) |
| `/neatmem:unpause` | Resume capturing and injecting |

## Verify

1. In a project directory, tell Claude: *"Remember that my build command is make -j8."*
2. `/exit` — the session-end flush extracts the memory within seconds.
3. Start a new session in the same directory and ask about it. The prompt triggers a search and the answer should recall the fact.
4. Server-side check: `curl -X POST http://localhost:8790/v2/memories/ -H 'Content-Type: application/json' -d '{"filters":{"user_id":"<your-account>"}}'`

## Troubleshooting

- **Plugin not active**: plugins load at session start — open a new session. `claude plugin list` should show `neatmem@neatmem` as enabled.
- **No memories created**: run `/neatmem:status` and confirm the server is reachable (`curl $NEATMEM_API_URL/v1/ping/`). Capture resumes automatically once it is.
- **No injected context on a prompt**: prompts shorter than `MIN_QUERY_CHARS` (default 5) skip auto-injection; `/neatmem:search` or the MCP tool always works.
- **Memory saved in another project not found**: search always filters by the current repository. `search_scope=mine` only narrows "repository-shared plus yours" to "yours" — it does not search across projects.
- **Changed server-side recall settings not taking effect**: clients apply server settings when a session starts; restart the session.
