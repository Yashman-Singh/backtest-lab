import { expect, test } from "@playwright/test";

// Phase 0 placeholder. Phase 3 fills with: sign in → run backtest → see equity curve.
test.skip("studio happy path", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle(/Backtest Lab/);
});
