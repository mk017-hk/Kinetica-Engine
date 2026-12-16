# Kinetica motion and ball reconstruction

**Owner approved starting the upgrade.** Stage A is first, within Milestone 4. [NEXT.md](NEXT.md) records the current checkpoint. The owner has deferred Blender, character appearance and Unreal.

**First result to ask for.** For any one frame, show where each joint and the ball came from, what was estimated, what was corrected, and how far it moved. Make that reproducible before changing the movement.

## Updated implementation ownership

The owner assigned C3–C10 implementation to Claude Code. Follow
[the detailed coding brief](CLAUDE_C3_C10.md) and [NEXT.md](NEXT.md).
The earlier planning table below is retained for context.

## Original proposed division of work

| Work | Suggested lead | Independent check | Dependency |
|---|---|---|---|
| A. Preserve the full motion record | Codex | Claude Code | Owner's go-ahead |
| B. Stabilise the pitch camera | Claude Code | Codex | A's frame conventions |
| C. Validate and lock planted feet | Codex | Claude Code | B's reliable intervals |
| D. Automate ball observations and contact | Claude Code | Codex | Start image tests after A. Use B and C for 3D contact |
| E. Compare, correct and present evidence | Codex | Claude Code | Start baseline tests with A. Compare B–D before owner review |

These roles are proposals. Either agent can finish any unclaimed task. No agent runs automatically. One agent owns the shared format and integration at a time. If working concurrently, use separate branches and directories. Reserve B for camera files and D for ball files. Coordinate before touching shared readers, the preview, rig, build files or documentation. Exchange exact commits and fresh evidence. Record whether review was independent or self-checked.

## A • Retain the 77-joint source

Start with [tools/kinetica_gemx.py](tools/kinetica_gemx.py), [BodyMotion.cpp](kinetica/src/pitch/BodyMotion.cpp), [BodyMotionLifter.cpp](kinetica/src/pitch/BodyMotionLifter.cpp) and [skin.py](tools/rig/skin.py). The current motion file **already contains 77 named camera-space joint positions**. The 22-joint red rig is a separate view.

1. Inventory what survives each reader, transform and export. Write a failing test for the first actual loss. Keep the original motion file immutable and keep version 1 readable.
2. Preserve native frame IDs, timestamps, units, axes, model identity, body scale, parent relationships, camera source and existing contact scores. Distinguish directly observed pixels, model estimates, interpolation, manual labels and corrections. Record unavailable values explicitly. Contact scores are not joint confidence.
3. Preserve native body pose parameters and rotations where the model provides them in future runs. Record derived orientations separately. A single bone direction cannot recover twist. Eye landmarks cannot establish gaze. Never fill missing channels with plausible-looking data.
4. Verify all 107 × 77 entries, ordering, time and transforms. Test missing and swapped joints, invalid numbers, time gaps, wrong-handed rotations and legacy input. Regenerate the red player and independent ball. Require the existing 22-joint export check to pass. Show one annotated frame and the largest raw-to-corrected difference.

**First small commit after approval** — tests and an inventory of the current reader/writer boundary. Defer schema changes until the loss is demonstrated. No new inference is needed for the saved positions.

## B • Stabilise the camera

Work in `kinetica/src/pitch/{ShotCamera,PitchCalibrator,PitchLineDetector,CameraPose}.cpp`. Keep correspondence solving, measured line support, two-way scoring and the current rejection gates. Use grass features and markings to constrain pan, tilt and zoom over a shot. Reset at cuts and report uncertainty across gaps. Never promote an interpolated frame to a measured solve.

Compare against the same 134-frame window, the 150-frame survey, known-camera tests, a pan, a cut and a separate authorised shot. Report direct, tracked, interpolated and refused counts separately. Record landmark error, camera displacement against grass flow and worst failures. Reject improvements obtained by hiding failures or increasing false fits.

## C • Ground contact and balance

Compare the original contact scores against annotated heel/toe plants and local grass flow. Check which foot landmarks are actually available. Distinguish landing, planted stance, rolling off the toe, swing and airborne motion. Start with a reversible correction layer for root and leg joints using bone lengths, joint limits and soft contact constraints. Leave the original skeleton untouched. Avoid locking a kicking foot or forcing a boot onto the ground while jumping.

Report horizontal slide in m/s at median and p95, penetration in cm, contact counts, false locks, bone-length drift and change in image fit. Show raw and corrected runs on identical frames and the same contact pairs, including a failed example. Check wider coverage separately. A solver cannot prove accuracy by scoring only its own locks.

## D • A ball that can leave the boot

Start with [track.py](tools/rig/track.py). Keep the existing manual mode as a reference. Track the ball independently with position, visibility and uncertainty, including unknown intervals. Test missed detections, occlusions, other white objects and off-screen passes. Measure automatic tracking **with labels withheld** on new clips. Do not score against a track refined from the same seeds as if it were independent truth.

Use camera rays, rolling or airborne state, gravity and nearby foot geometry to propose 3D paths. Compare changes of velocity to boot proximity and time. The ball must never inherit a foot transform. Preserve raw pixel positions and each contact correction. Evaluate pixel error, track coverage, contact precision and recall, timing error in frames, foot identity and separation after release. At 25 fps each frame spans 40 ms. Mark unresolved impacts as intervals. Spin, height, impact forces and ball compression require independent evidence.

## E • Evidence and review

Freeze an evaluation set before tuning. Include reception, dribbling, a pass, sprinting, a jump, a pan, occlusion and a cut, subject to authorised data. Keep No. 42 for development. Compare projected joints, silhouette where visible, boots, ball and camera motion to independent image annotations. Show both input and correction in the same camera. Use a report first, then bounded optimisation with a rollback if holdout errors rise. Mark missing measurements, confidence and manual work in the video and report.

**Proposed targets** for eligible shots are below 0.10 m/s median planted slide, below 1 cm ground penetration during contact, below 0.5% bone-length variation and above 95% accepted camera coverage. These are aspirations. Report the denominator, rejected frames and worst cases even when a target is missed. Do not change acceptance thresholds just to hit a percentage.

**Stop at Milestone 4.** Give the owner a private side-by-side video, overhead view, freely inspectable rig, per-frame numbers, test results, timings and known defects. Wait for owner review. Milestones 3, 5, 6 and Phase 3 remain separate decisions.

## Later research, outside this handoff's execution scope

1. Estimate centre of mass, segment velocities, momentum and balance only after scale, time, contacts and derivatives are validated. Publish the body-mass assumptions and sensitivity to errors.
2. Investigate inverse dynamics, loads, friction and player collisions with suitable reference data. Validate ground forces against force plates and muscle estimates against EMG. Single-camera poses cannot uniquely recover these quantities.
3. Fit flight, spin, drag, rebound and rolling resistance with high-speed or multi-view data when available. Separate physical simulation from filmed observations. Use independently measured contacts for impact validation.
4. Evaluate player-specific running and dribbling profiles across held-out matches after identity continuity is established. Keep rendering and character work deferred.
