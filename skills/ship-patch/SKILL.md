---
name: ship-patch
description: Promote a verified llama.cpp change into the shipped build (patches/series), rebuild the shipped binaries, restart the live server, and update the docs. Use only after an interleaved A/B shows a real gain with identical greedy output.
---

# Ship a patch

1. Commit the change in its worktree as ONE self-contained commit with a message that states what it does,
   the measured gain, and the kill switch. The commit must sit on top of the current series head (the
   last patch in patches/series). If it was developed on an older base, cherry-pick it onto a worktree at
   the series head first and re-run the tests.
2. Export it with the next number:
   ```sh
   git -C vendor/wt-<name> format-patch -1 <sha> --start-number <NNNN> -o patches/series/
   ```
3. Rebuild the shipped tree from scratch (clean clone at the pinned commit, all patches applied in order):
   ```sh
   ./scripts/build-llama.sh > /tmp/build.log 2>&1; tail -3 /tmp/build.log
   ```
   A patch that doesn't apply means it wasn't based on the series head. Fix it in a worktree, not in vendor/llama.cpp.
4. Verify the shipped binary itself: ab-benchmark skill with `shipped` vs the previous build (a worktree at
   the old series head), and `shipped` with the kill switch set. The kill switch must reproduce the old
   numbers.
5. Restart the live server if you stopped it (`nohup ./scripts/serve.sh > server.log 2>&1 &`).
6. Docs:
   - patches/README.md: add a row (number, origin, what/why, measured gain, kill switch, shipped yes).
   - README.md: update numbers or tables the change affects.
   - docs/PERF-NOTES.md: add it to "Shipped wins". Move or remove its open lead.
   - AGENTS.md "Current numbers" if the headline changed.
   - Save the raw A/B under bench/<experiment>/.
