# Kinetica • shared checkpoint for Codex and Claude Code

**Stage A authorised.** Codex is working on the motion record. Claude Code is the proposed reviewer. Read [HANDOFF.md](HANDOFF.md) in full first, then [CLAUDE_HANDOFF.md](CLAUDE_HANDOFF.md), [CLAUDE.md](CLAUDE.md) and [GEMX_HANDOFF.md](GEMX_HANDOFF.md). Use [STATUS.md](STATUS.md) for the later measurements, [README.md](README.md) for commands, [MODELS.md](MODELS.md) and [FOOTAGE.md](FOOTAGE.md) for rights. See [M4_PLAN.md](M4_PLAN.md) for the proposed order and responsibilities.

## Resume here

- Use `codex/m4-motion-audit` from the pushed `codex/m4-coordination` at `0cb3847`. The pre-upgrade baseline is `55469e8` on `codex/m4-red-rig`. Record the full current commit with `git rev-parse HEAD`. The dated branch notes in earlier handoffs describe earlier snapshots.
- At handoff, GitHub main and `claude/start-claude-md-i15Nu` pointed to `7b093b7`. That history diverges at `69e3979`. The bundle preserves it as `reference/main-7b093b7`. Check `git log --left-right --cherry-mark --oneline 7b093b7...HEAD` before any future integration. Two changes have equivalents on both sides. Compare the other preview, camera, speed and GEM-X changes independently. Keep both histories intact.
- The older planning bundle starts from the coordination branch. Use the latest audit branch for work. A bundle clone's origin is a file. No automatic push, paid job, new login or background agent is set up. In the original workspace leave the separate untracked `tools/unreal/` directory alone. The kit excludes it.
- **Audit at 0cb3847.** The Python writer saves all 77 camera positions but drops decoder timestamps, 2D scores and SOMA pose parameters. The C++ reader keeps positions and contacts, ignores model metadata and timestamps and silently labels any unexpected box source as interpolated. The lifter transforms all joints on calibrated frames. The preview logs only the selected 22. The red rig uses all 77 as input and exports 22 by design. Its name check covers only 29. Ball samples omit the position before contact fitting.
- Before the fix, `build/bin/hm_tests --gtest_filter=BodyMotionFile.*` passed 8 of 10 checks. Reversed timestamps and unknown box sources were accepted. Mirrored camera detection already works. Next fix these failures, retain the native records alongside the gameplay view and replay the private baseline.
- At 4a15aa3 the two regression tests failed as expected. After the reader fix all 19 body-motion tests passed on Linux. Next export the full input and the pitch result together.
- `kinetica_preview --place-only` retained the entire 107-frame source with 57 pitch placements. All 397 C++ tests passed. A separate CPU replay of 91563–91578 passed check_preview.py with 15 placements. Next verify the native channels and rig scale.
- The writer now carries native pose parameters, observations, decoder time and hierarchy. 19 Python tests passed. Saved 161-frame trial parameters survived JSON serialisation separately from the later 107-frame clip. No fresh model inference performed.
- Passing the new record to fit_player.py uses the measured scale 1.09006847. All 107 ball offsets and root positions now survive in track.json. Both GLBs still matched the old baseline byte for byte when rebuilt with the historical scale 1.06587. The expanded suite passed 20 Python tests.
- tools/review_motion.py rendered the 107 frames at 25 fps. The first draft cropped out the incoming pass. The final checks keep the projected player and ball in view and mark frames without pitch placement.
- Stop before charges, logins or missing data. No new weights. The existing licence questions in MODELS.md remain open. Keep all private files outside Git. Milestone 4 awaits review. Leave tracking across players, Unreal, Blender and later milestones alone.

## Which data to trust

Use the private No. 42 kit only in the owner's authorised workspace. The red shirt is the preview character. The player in the footage wears sky blue. The source is 25 fps, 1920 × 1080. Add 91400 to local frame IDs. The original preview starts at local 113 and ends at 246 inclusive. Seed `163:493,548`. Local 113–219 correspond to match 91513–91619. The last 27 preview frames lack a supported camera and have no saved body.

| Saved evidence | Limits |
|---|---|
| motion.json, 107 frames × 77 camera-space positions | 57 directly calibrated frames, 50 with interpolated camera input. Pitch placement is supported on 57. No original native pose rotations or per-joint confidence in this file. |
| reference/Play.glb and Red.glb | The 22-joint local playback uses grass motion and grounds the lowest boot. It cannot demonstrate a real jump or correct absolute pitch travel. |
| ball-labels.json and reference/track.json | Manual seeds and four touch hints. Assumed upward launch speed of 3.1 m/s. Fitted pixel error is internal agreement. |
| reference/RTX-results.json and STATUS.md | Previous run measured 2.35 m/s median foot slide on 15 samples. This is a defect. The 2.46 px projection result compares to the model's own observations. |

The kit omits weights, the full match, raw model caches and the corresponding RTX preview frame log. Do not substitute a CPU frame log or a short speed-test motion file. The full camera survey and new ground-truth checks require separate inputs. Confirm rights before any distribution. Keep the match link private and revoke public link sharing when no longer needed.

## Offline baseline check

Use a fresh directory with the checkout and `private-42` side by side. From the checkout in Bash, with Python, NumPy, SciPy and OpenCV available, run the following. Use a new output directory for each run. On systems with shasum use `shasum -a 256 -c SHA256SUMS`.

```bash
set -e
git status --short --branch
git rev-parse HEAD
(cd ../private-42 && sha256sum -c SHA256SUMS)
python3 -m unittest tools/test_kinetica_gemx.py
python3 tools/check_rig.py ../private-42/motion.json ../private-42/reference
python3 tools/fit_player.py ../private-42/motion.json ../out/red-baseline \
  --video ../private-42/no42-source.mp4 --ball ../private-42/ball-labels.json --scale 1.06587
python3 tools/check_rig.py ../private-42/motion.json ../out/red-baseline
cmp ../private-42/reference/Red.glb ../out/red-baseline/Red.glb
cmp ../private-42/reference/Play.glb ../out/red-baseline/Play.glb
```

Expected reference check — 13 Python tests, 107 frames, 22 exported joints and 107 ball positions. The saved joint round-trip maximum was about 6.65 × 10⁻⁸ m. If bytes differ on another platform, preserve the outputs and compare decoded data, timestamps and errors before drawing conclusions. This checks repeatability only. Never use a round trip as evidence that the player moved correctly.

## Handing over mid-task

Use one writer per task. Before editing, record who owns the files, agreed scope, branch and starting commit. The other agent can review a separate checkout. If taking over, first confirm the previous writer stopped. Check status and diffs before switching. Keep any unrelated work intact.

Update this checkpoint after each small tested commit, before a long run and at 15% remaining if shown. Credit meters may be unavailable. A new session needs the most recent saved checkpoint. It has no access to unsaved chat or edits on another machine. Use this block for each update.

```text
Owner approval and scope
Writer, reviewer and files claimed
Branch, last code commit, pending edits and any running process
Exact command, environment, exit status and strongest result
Failed checks, known limits and private evidence location
Next single action, expected result and stop condition
```

Commit only the intended source or documentation. Record the code SHA in the following checkpoint commit. For a separate machine, inspect the outgoing changes and use a new private bundle after each handoff. Run from the active branch after committing the checkpoint.

```bash
git status --short --branch
git log -1 --oneline
git bundle create ../Kinetica-next.bundle "$(git branch --show-current)"
git bundle verify ../Kinetica-next.bundle
git bundle list-heads ../Kinetica-next.bundle
```

Give the owner the latest bundle and branch name. Clone it into a new directory with `git clone -b BRANCH ../Kinetica-next.bundle Kinetica-resume` using the listed branch and actual bundle path. Keep the original reference bundle for the separate upstream history. Share no private recordings or weights via Git. The owner must start the next agent if the sessions are separate.
