default:
    @just --list

# Boot both apps. Web on :3000, API on :8000. Ctrl-C kills both.
dev:
    #!/usr/bin/env bash
    set -euo pipefail
    trap 'kill 0' EXIT
    pnpm --filter web dev &
    uv --directory apps/api run uvicorn app.main:app --reload --port 8000 &
    wait

# All tests. Pytest first (fast in scaffolding) then Vitest.
test:
    uv --directory apps/api run pytest
    pnpm --filter web test --run

# Lint everything. Pyright lives here (not in lefthook) per plan §1 Q9.
lint:
    pnpm biome check .
    uv --directory apps/api run ruff check .
    uv --directory apps/api run ruff format --check .
    uv --directory apps/api run pyright

# Auto-format. Run before committing if you skipped lefthook.
format:
    pnpm biome format --write .
    uv --directory apps/api run ruff format .
    uv --directory apps/api run ruff check --fix .

# Schema codegen. Stub in Phase 0; wired in Phase 3.
gen:
    @echo "schema codegen — wired in Phase 3"

# Nuke generated artifacts. Source files are not touched.
clean:
    rm -rf apps/web/.next apps/web/node_modules node_modules apps/api/.venv \
        apps/api/.pytest_cache apps/api/.ruff_cache packages/*/node_modules

# One-time setup after fresh clone.
install:
    pnpm install
    uv --directory apps/api sync
    lefthook install
