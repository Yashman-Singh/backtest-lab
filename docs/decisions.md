# Architecture Decisions

Decisions made during the build of Backtest Lab. Each entry: *Decision*, *Why*,
*Revisit when*. New ADRs append to the bottom; never edit historical entries —
supersede them with a new one.

---

## ADR-001: Route handlers + Zod, no tRPC

**Decision.** The Next.js app exposes Phase 3 endpoints via standard App Router
route handlers (`app/api/.../route.ts`). Request/response shapes are validated
at the boundary with Zod schemas from `packages/schema`. No tRPC.

**Why.** [spec.md §3.1](../spec.md) diagram mentions tRPC, but [§9.1](../spec.md)
lists conventional REST routes and [CLAUDE.md](../CLAUDE.md) treats route
handlers as the contract. Two Next ↔ FastAPI endpoints don't justify a tRPC
build step; `packages/schema` already provides typed boundaries via shared Zod.
Keeping the surface minimal also makes the deferred internal/`X-Internal-Auth`
header validation easier to reason about.

**Revisit when.** The web app starts calling more than ~6 distinct backend
operations directly, OR we need typed subscriptions/streams the SSE proxy
can't model cleanly.

---

## ADR-002: Clerk for auth, Supabase as pure Postgres

**Decision.** Clerk handles all authentication (sign-in, JWT issuance, session
management, pre-styled components). Supabase is used only as a managed Postgres
host — not for its own auth provider. Drizzle ORM connects via the Supabase
service-role key.

**Why.** Clerk's drop-in components save UI time and the JWT-template-into-
Supabase-RLS integration is a stronger portfolio signal than rolling auth from
scratch. [spec.md §3.2](../spec.md) flagged Supabase Auth as an alternative;
[§8](../spec.md) and [CLAUDE.md](../CLAUDE.md) both already assume Clerk, so
divergence would have been a footgun.

**Revisit when.** Clerk's free tier (10K MAUs) is no longer sufficient, OR we
need server-to-server auth flows Clerk doesn't model well.

---

## ADR-003: Drizzle service-role + explicit `where user_id` (RLS deferred)

**Decision.** Drizzle uses Supabase's service-role key, which bypasses Postgres
row-level security. Every Drizzle query that touches user-owned tables MUST
include `where(eq(table.user_id, userId))` with the userId from `requireUser()`.
A grep-based unit test (`test_no_unfiltered_queries`) asserts no query escapes
this rule. RLS is configured for the public-share path only.

**Why.** The two viable Clerk + Supabase RLS patterns are: (a) service-role +
explicit filters, (b) per-request JWT-scoped Postgres connection. (a) has less
surface area to misconfigure, easier observability (queries show up unmasked
in logs), and the grep test gives us a recruiter-visible "I think defensively
about data leakage" signal. (b) has subtle gotchas around connection pooling
and JWT refresh.

**Code-level guard:** [apps/web/lib/db/index.ts](../apps/web/lib/db/index.ts)
carries an explicit comment: *"service role bypasses RLS — every query MUST
filter by `user_id`; see `test_no_unfiltered_queries`."*

**Revisit when.** The data model grows beyond ~5 user-scoped tables (the grep
test starts being a maintenance burden), OR we ship multi-tenant features where
hierarchical access control is required.

---

## ADR-004: Shared-secret header for Vercel ↔ Fly internal API

**Decision.** All requests from the Next.js app to the FastAPI service carry an
`X-Internal-Auth: $INTERNAL_API_SECRET` header. FastAPI middleware compares the
header to the env-configured secret in constant time and returns a bare HTTP 401
on any mismatch — no body, no distinguishing missing-vs-wrong. Secret is
generated via `openssl rand -hex 32` and rotated by re-deploying both sides.

**Why.** [spec.md §9.2](../spec.md) suggests "Cloudflare Tunnel or shared-secret
on the same VPC" — but Vercel and Fly are not on the same VPC. A shared secret
is the simplest defensible boundary for a portfolio app, and the bare-401
response avoids leaking timing or content signals about the misconfiguration.

**Revisit when.** Fly Machines private networking integrates with Vercel
egress, OR we add a third caller (e.g., a separate worker) and key rotation
becomes painful.
