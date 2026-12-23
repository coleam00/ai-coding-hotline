# Land policy (land_gate: policy)

This project runs with very little human in the loop on purpose (MISSION.md). A ready change **lands
without an ask** when all of these hold:

1. The verdict is ready and the final check round passed.
2. `validate_command` passes on the tree that would land (ruff + pytest + the text simulations in scenarios.yaml).
3. The host's checks (GitHub CI) are green at the change's head.
4. It touches none of the protected paths below.

**Protected paths (a change touching any of them is asked about, never landed by policy):**
- `MISSION.md`
- `.archon/` (the factory's settings, policies, rulings and workflows)
- `budget.json` and anything that sets prices shown as live (not test-mode) or switches Stripe to live
- The opening disclosure line and the per-caller limits in the agent
- `.github/workflows/`

**Merge:** squash, delete the branch.

**After landing must hold:** `main` passes `validate_command`. Deploys are not the factory's job: the
loop outside the repository deploys `main` to staging, smoke-tests it, promotes it, and files an issue if
any step fails.
