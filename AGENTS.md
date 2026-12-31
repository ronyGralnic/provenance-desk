# AGENTS.md

Guidance for coding agents (Cursor, Claude Code, Codex) working in this repository.

## Commands
- Install: `uv sync` and `cd web && npm ci`
- Test (offline, no keys): `uv run pytest -q`
- Lint and types: `uv run ruff check src tests && uv run mypy`
- Eval gate: `uv run python evals/run_evals.py all --check`
- UI: `cd web && npm run lint && npm run typecheck && npm run build && npm run e2e`

## Architecture in one paragraph
`provdesk.desk.Desk` owns the data services (Chroma + BM25 store, ownership graph, sanctions
list, DuckDB trade data). `provdesk.investigation` builds an evidence bundle and a rule-based
dossier. `provdesk.agents` runs a lead agent with four specialist agents (OpenAI Agents SDK,
native Claude adapter in `llm/claude_model.py`); every tool call passes the ACS guardian in
`security/acs.py`. FastAPI (`api/app.py`), MCP (`mcp/server.py`) and the Next.js UI (`web/`)
are thin layers over these.

## Rules
- Keep tests offline. Use `ScriptedModel` or the fakes in tests; never call the API in tests.
- Data is synthetic. Do not add real people or companies.
- Do not weaken a guardrail to make a test pass; fix the cause or ask.
