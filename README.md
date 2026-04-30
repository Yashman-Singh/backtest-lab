# Backtest Lab

> Describe a trading strategy in plain English. Get a properly rigorous backtest with full
> drawdown, walk-forward, and overfitting analysis. The LLM translates and explains; it
> never picks trades.

This is the scaffolding commit. Full README ships in Phase 6 — see [spec.md §13](spec.md).

## Stack

- **apps/web** — Next.js 16 + React 19 + Tailwind v4, Clerk auth, Recharts/d3 viz
- **apps/api** — FastAPI 3.12 + vectorbt + Pydantic v2, Anthropic Sonnet 4.5
- **packages/schema** — shared `StrategySpec` types (Pydantic ↔ Zod)

## Quick start

Prereqs: `node 20`, `python 3.12`, plus `uv`, `pnpm`, `just`, `lefthook` on `$PATH`.

```bash
just install     # pnpm install + uv sync + lefthook install
just dev         # web on :3000, api on :8000
```

Sanity check:

```bash
curl http://localhost:8000/healthz       # → {"status":"ok"}
curl http://localhost:3000/api/healthz   # → {"ok":true}
```

## Layout

```
backtest-lab/
├── apps/
│   ├── web/        # Next.js 16
│   └── api/        # FastAPI service
├── packages/
│   └── schema/     # shared types
├── docs/
│   └── decisions.md
├── justfile
├── biome.json
├── lefthook.yml
├── pnpm-workspace.yaml
└── spec.md         # authoritative product spec
```

See [spec.md](spec.md) for the full product spec and [docs/decisions.md](docs/decisions.md)
for architecture decisions made during the build.
