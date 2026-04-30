# claude.md

Standing instructions for Claude Code working in this repo. Read this every turn. The product spec lives in `spec.md` — read it before making architectural decisions.

## Tooling (non-negotiable)

- Python: **uv** for all package management. Never `pip install`. Use `uv add`, `uv sync`, `uv run`.
- Python lint/format: **ruff**. Type check: **pyright**. Tests: **pytest**.
- TS/JS: **pnpm** workspaces. Lint/format: **Biome**. Tests: **Vitest**. E2E: **Playwright**.
- Git hooks: **lefthook**. Task runner: **justfile** at repo root.
- Node: 20 LTS. Python: 3.12.

## Code style

- Python: Pydantic v2 everywhere user data crosses a boundary. `model_config = ConfigDict(extra="forbid")` on every model that ingests external input.
- TS: strict mode on. No `any`. Zod for runtime validation at API boundaries.
- Async by default in FastAPI. No sync route handlers.
- Errors: typed exceptions in Python (`class StrategyValidationError(Exception)`), Result-style returns or thrown errors in TS — pick one per package and stick with it.
- Comments or documentation explaining *what* the code does where needed.
- Up to date README.md and .gitignore files after significant edits.

## Architecture rules

- The LLM never writes executable code. It fills `StrategySpec` JSON, validated by Pydantic, executed by pre-written templates. This is a hard boundary — do not relax it.
- Frontend talks to the FastAPI service only through Next.js route handlers, never directly. Browser never sees the FastAPI URL.
- Every external API call (yfinance, Anthropic, FRED) goes through a thin adapter module with caching and rate limiting. No raw `requests.get()` in business logic.
- Time-series data: pandas DataFrames internally, parquet on the wire, JSON only at the UI boundary.

## Hygiene that ships in v1

- Time-aware splits only. No `train_test_split(shuffle=True)`. Add a unit test asserting this.
- Transaction costs and slippage applied to every backtest. Default 5 bps and 2 bps respectively.
- Indicators emit NaN during their warmup window. Backtest skips NaN periods.
- Numba warmup runs in FastAPI's `lifespan` startup hook.

## When to ask me vs. decide yourself

**Decide yourself:**
- File layout within an already-specified directory
- Variable and function names
- Choice between two equivalent library functions
- Test cases for a module I asked you to write
- Whether to extract a helper

**Ask me first:**
- Adding a new top-level dependency
- Changing the directory structure laid out in `spec.md` §11
- Modifying the `StrategySpec` schema
- Anything that touches auth, billing, or data persistence boundaries
- Adding a new external API integration

## When to prompt me to do something manually

You can't do these. Tell me clearly when I need to:

- Create the Clerk application and paste the publishable + secret keys into `.env.local`
- Create the Supabase project and paste the DB URL + service role key
- Create the Upstash Redis instance and paste the URL + token
- Create the FRED API key (free, https://fred.stlouisfed.org/docs/api/api_key.html)
- Paste my Anthropic API key into `.env`
- Run `clerk` dashboard configuration (allowed redirect URLs, JWT template for Supabase RLS)
- Run database migrations (`pnpm db:push` after you've updated the Drizzle schema)
- Deploy: link the Vercel project, link the Fly app, set production env vars

When you hit one of these, stop, list exactly what I need to do with copy-pasteable commands or URLs, and wait.

## Output format when working

- One change per turn unless I say otherwise. Don't refactor adjacent code without asking.
- When generating multi-file changes, list the files first, then write them.
- After writing code that I'll need to test, give me the exact `just` or `uv run` command to run it.
- Don't commit. I commit. You can suggest a Conventional Commit message.

## Things to refuse / push back on

- Requests to have the LLM emit Python or shell code that gets executed
- Requests to skip Pydantic strict validation "for speed"
- Requests to drop the trustworthiness panel features — that is the project
- Adding Turborepo, Storybook, Husky, Jest, Docker Compose, or i18n. These are explicitly out of scope per `spec.md` §14.5.

## When stuck

If a library behaves unexpectedly, check the version first (`uv pip show <pkg>` or `pnpm why <pkg>`). vectorbt and yfinance both have breaking changes between minor versions — pin exact versions in lockfiles.

If a design choice in `spec.md` seems wrong as you implement, say so explicitly and propose the alternative. Don't silently deviate.
