# Tests

- **Agent behaviour** is tested with the LiveKit Agents test framework in `tests/` (pytest): `session.run`,
  `expect` on function calls, and `.judge(llm, intent=...)` for answer quality. Mock tools that hit the
  network. Every bug fix adds a test that failed before it.
- **Simulations** are the voice check: every change that touches how the agent answers adds or updates a
  scenario in `scenarios.yaml` (the starter's file at the repo root) (each scenario needs an `id`). An issue filed from real calls
  ships the scenario it carries. Keep `scenarios.yaml` fast: at most 25 scenarios; move older ones to
  `scenarios-regression.yaml` (run nightly, not on every change).
- **The site** has its own tests where it has logic (pricing, checkout, the ledger and scoreboard maths).
- `validate_command` runs ruff, pytest and the core text simulations; all three must pass. Never weaken a test or a
  scenario to make a change pass: say why it is wrong instead.
