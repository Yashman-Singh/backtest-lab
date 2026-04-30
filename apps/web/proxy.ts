import type { NextRequest } from "next/server";
import { NextResponse } from "next/server";

// Phase 0 stub. Phase 3 swaps this for Clerk's proxy export to gate
// /(app)/* and /api/* (except public-share routes).
//
// Next.js 16 renamed the convention: file is `proxy.ts`, export is `proxy`.
export function proxy(_req: NextRequest) {
  return NextResponse.next();
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
