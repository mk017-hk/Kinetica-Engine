# Claude Code • Kinetica 3D animation implementation brief

**Claude owns all implementation, tests, integration, renders and commits for C3–C10.** Codex is available for independent review. The owner wants a convincing 3D footballer in motion from any viewing angle. EA FC is the quality reference. Use Kinetica's own assets and permitted data. A convincing broadcast overlay alone cannot establish success.

## Start here

Read HANDOFF.md in full, CLAUDE_HANDOFF.md, CLAUDE.md, GEMX_HANDOFF.md, NEXT.md, STATUS.md, MODELS.md and FOOTAGE.md. This brief supersedes the proposed division of work in M4_PLAN.md. The latest direct reconstruction is on **origin/codex/m4-body-c2**, including bf2360c. Fetch that branch before coding. The previous Claude branch and main lack the integrated C2 changes. Use a clean sibling worktree, preserving existing work and untracked tools/unreal/.

```sh
git fetch origin codex/m4-body-c2
git worktree add -b claude/m4-native-motion ../Kinetica-native origin/codex/m4-body-c2
cd ../Kinetica-native
git merge-base --is-ancestor bf2360c HEAD
```

If resuming, use the existing worktree. Follow the owner's standing Git instructions. Use small, tested commits authored as mk017-hk (79201043+mk017-hk@users.noreply.github.com) on the separate branch. Push checkpoints and update NEXT.md with commit, commands, results, regressions, open issues and next action. Do not merge main. Keep media, models, private paths to shared links, derived motion and training outputs out of Git. Stop before fees, login or missing required data. No rented GPU restart. Respect the M4 review gate. C10 is a design for Milestone 5 pending explicit go-ahead. Leave Milestone 3, Phase 3, Blender and character redesign alone.

## First deliverable and comparison protocol

1. Freeze the existing rig, camera, timing and source data. Start with AFC-MF-03 frames 2073–2169, 97 frames at 25 Hz. Use the private Kinetica-Direct/motion.json generated directly from the source, plus result/frames.jsonl. If absent, regenerate via the README direct video command from the authorised original. Never trace the earlier preview, copy its hand keys or train on this review interval. Use the existing calibrated No. 42 replay as a separate regression. Log actual source hashes and frame IDs. Check native rotation availability for each clip before choosing comparisons.
2. Generate matched C2 baseline and candidate renders from the same file. Include the source, native 77-joint skeleton, target skeleton and skinned model. Render fixed front, rear, side and overhead views at native speed and quarter speed. Keep scale, heading convention, camera and lighting constant across versions. Add a turntable on a paused turn and kick. A rotating camera during motion can hide faults.
3. Keep source poses immutable. Save versioned private per-frame outputs with source frame, PTS, coordinate space, units, parent indices, rest transforms, root, local rotations, reconstructed positions, correction deltas and reasons, confidence provenance and missing values. Separate hip-relative motion from calibrated world motion. Keep C1 and C2 selectable. Implement opt-in stages and independent switches for constraints, contact, smoothing and learned corrections. Unknown data stays unavailable. Refuse incompatible inputs explicitly.
4. Report distributions and worst frame IDs for joint error, angular jumps, twist reversals, link length change, foot movement in stance, contact timing and mesh distortion. Compare against independent annotations where available. Keep model self-fit separate. The previous 12.37 px median and 29.51 px P95 are self-fit on confident body observations. The 43.5 cm floor spread makes world slide measurements invalid on that crop. Use calibrated intervals for world metrics. Track runtime and peak memory. Never trade worse kicks or tail errors for a better average without reporting it.

## C3 • Preserve native rotation and verify it before retargeting

**Commit 1 — typed data and tests.** Trace tools/kinetica_gemx.py, tools/rig/native.py, kinetica/include/Kinetica/pitch/BodyMotion.h and kinetica/src/pitch/BodyMotion.cpp. The direct file contains soma_incam. Add an optional typed native sample retaining global_orient (3), body_pose (228), transl (3), identity_coeffs (128), scale_params (57) and observations_px_score (77 × 3). Validate finite values, joint order, parents, counts, units and timestamps. Reject partial native sequences for C3. Legacy position-only files must still play explicitly in C2.

**Commit 2 — reference decoder.** Use the pinned GEM-X MotionGeometry and SOMA implementation to obtain the actual shaped rest offsets, rest frames and local rotation convention. Verify whether rotations include bind orientation and procedural transforms. Export a private reference of rest and posed transforms for a short clip. Compare per-joint forward kinematics against joints_cam_m across all 97 frames. Do not assume the rest skeleton is an identity T-pose or translate the pelvis twice. If the pose depends on shape or procedural joints, retain those evaluated transforms. Resolve discrepancies before touching the mesh.

**Commit 3 — native playback.** Add a native pose module under kinetica/src/skeleton with matching public header and tests. Use metres, radians, column vectors and one explicit quaternion layout at the boundary. Convert rotation vectors with the exponential map and a stable small-angle branch. Enforce consecutive quaternion sign continuity. For local transforms use world_child = world_parent × local_child. Convert the camera root into upright space once, using the saved levelling rotation from upright_joints. Extend the writer to retain that rotation. For old files recover it by proper rigid alignment of corresponding centred joints and verify residuals. Separate yaw from trajectory without discarding either. Preserve twist even where XYZ is unchanged.

Add an opt-in native viewer via kinetica/tools/kinetica_preview.cpp and PreviewRenderer.cpp. Test identity, pure axial forearm twist with identical endpoints, opposite quaternion signs, crossing 180 degrees, left/right asymmetry, non-identity bind pose and invalid parents. Proposed numerical gate is 1 mm maximum positional disagreement with the same SOMA reference and 0.1 degree angular disagreement on available reference frames. These are engineering targets, not measured results. If the C++ decoder cannot reproduce SOMA yet, expose the verified evaluated reference path clearly. **First evidence for the owner is the C2 versus native turn and kick, with the worst frames identified.**

## C4 • Rig-aware rotation transfer

Inspect SkeletonMapper.cpp, SkeletonRetargeter.cpp, RotationSolver.cpp and the GLB loader and skinning in kinetica/tools/PlayerModel.cpp. Add a RigProfile with semantic names, hierarchy, bind matrices, inverse binds, bone axes, scale, limits, twist chains and optional hand/toe maps. Validate a connected acyclic hierarchy, handedness, units, skin weights and rest-pose round trip. Support explicitly mapped humanoids. Reject ambiguous or unsupported rigs with actionable errors.

For a verified local convention L = B × D, compute D = inverse(B_source) × L_source. With A mapping source joint coordinates into target joint coordinates, use L_target = B_target × A × D × inverse(A). Keep target local offsets fixed. Map through global parent frames when hierarchies differ. Combine skipped source joints in order, distribute spine and twist over target chains with weights summing to one, and retain unmapped channels for richer rigs. Apply root scale once. Skin from posed global × inverse bind. Add a rotation-consuming PlayerModel path that bypasses the C2 position-to-direction solve. Test two distinct body proportions, A/T bind poses, extra twist bones, missing fingers, wrist pronation, neutral feet and forward head. Check all links within 1 micrometre of bind length in the rigid solver.

## C5 • Whole-body constraints

Keep C2 as a baseline and initialise from C4. Add a damped least-squares solver over pelvis translation and local rotation increments. Minimise weighted wrist, ankle, toe and head errors plus native orientation deviation, joint-limit penalties and temporal deviation. Scale metres and radians explicitly. Use swing/twist limits in anatomical bind frames, signed hinge flexion, a previous-frame bend plane near extension and soft limits before hard bounds. Include pelvis, clavicles and spine. Use two-link analytic IK as a warm start. Clamp steps, cap iterations, reject nonfinite or worsening updates, restore the last accepted pose and log residuals. Test unreachable targets, crossed limbs, crouches, planted pivot, fast kick, missing observations and cut resets. Inspect shoulders and elbows in profile.

## C6 • Foot contact, weight transfer and balance

Extend motion/FootContactDetector.cpp and signal/FootContactFilter.cpp. Derive heel, toe and sole markers from the target boots. Fuse native foot contact probabilities with height, foot velocity and local grass flow where reliable. Implement separate per-foot airborne, landing, stance, toe pivot and release states with hysteresis. Anchor only the contacting area, fade constraints, permit pivot and unlock the kicking foot. Solve pelvis and legs together through C5. Avoid forcing either boot down during jumps. Estimate centre of mass with documented segment mass assumptions. Use support and momentum as soft checks during dynamic movement. Log any root change. Test double support, sprint, pass, jump, camera pan and a cut. Compare median, P95 and maximum stance slip on identical pairs. Include the 15 existing No. 42 stance steps and independent labels. Report camera-relative evidence separately.

## C7 • Temporal continuity and mesh deformation

Audit signal/QuaternionSmoother.cpp, SignalPipeline.cpp and tools/SurfaceConstraints.h. Use overlapping shot-local windows with robust observation, angular velocity and acceleration terms. Use rotation log differences and real timestamps. Preserve rapid foot swings, impact timing and pivots. Never smooth across cuts. Recheck contact after filtering. Compare raw and filtered peaks and event timing. Test frame-rate changes and window seams.

Evaluate linear blend versus dual-quaternion skinning on rigid transforms, with correct antipodal weight handling. Keep nonrigid scale on a compatible path. Measure edge stretch, seam splits, volume loss and clipping at shoulders, waist, knees and shorts. Add pose-driven correctives only where authorised assets support them. Muscle shape inferred from a pose must be labelled as such. Actual activation is unavailable from these clips.

## C8 • Football motion learning

The existing tools/train_joint_gaps.py is only a small 2D control. First audit permitted 3D supervision, file hashes and rights in FOOTAGE.md and MODELS.md. Freeze splits by match, event, player and alternate view before building windows. Exclude both development previews from claims of independent performance. Do not treat a second angle or overlapping windows as independent examples. If suitable data is missing, record the exact gap and stop that training path.

Implement a separate PyTorch temporal residual model under kinetica/training. Inputs are root-relative rotations in 6D, velocities, masks, confidence and contacts. Predict bounded local corrections, root velocity residuals and contact logits. Use losses for geodesic rotation, FK position, reprojection, velocity, contact and sliding only where corresponding labels exist. Distinguish reference motion capture, teacher estimates and manual annotations. Compare with C7 and a no-correction baseline on unseen full plays. Reject regression in foot timing or worst-case errors. Record reproducible seeds and manifests, keep weights private and validate ONNX parity on CPU before opt-in runtime integration. No paid runs or new gated downloads.

## C9 • Ball tracking and interaction

Replace private render heuristics with tested modules under kinetica/src/motion. Detect the ball independently in original pixels and associate candidates over time using uncertainty, velocity and cut resets. Store observations, confidence, gaps and visibility. Compare against manually annotated held-out centres. Avoid silently filling long gaps. For reliable calibrated shots fit rolling, bouncing and flight segments to camera rays with gravity, pitch bounds and ball radius. Use image evidence for transitions. Infer contact candidates from boot surface distance, relative approach and change in velocity. Refine timing between frames only with support, retain uncertainty and reject impossible teleports. Do not drag the ball onto a foot. Keep spin, compression, friction and force unavailable unless supported. Validate projected error, flight arcs, contact timing, penetration and missed touches. For this uncalibrated Arsenal shot keep 2D tracking separate from any labelled depth hypothesis.

## C10 • Unreal playback, Milestone 5 only

After owner approval, add an exporter beside kinetica/src/export/JSONExporter.cpp and BVHExporter.cpp. Audit local tools/unreal/ before touching it. Use an approved exporter and named target skeleton. Bake C4–C9 local rotations, exact timestamps, root motion and independent ball transforms. Convert units and handedness once through a tested basis matrix. Verify root-motion and in-place clips, contact markers, scale, orientation, loop boundaries and a pass in the actual Unreal importer. Compare imported world joint transforms against the baked reference at every frame. Report any unavailable editor or SDK. Do not claim engine playback from a file-only test.

## Definition of a checkpoint

Register new C++ sources and tests in kinetica/CMakeLists.txt. Run the relevant Python tests, rebuild kinetica_preview and hm_tests, and run the full C++ suite before each stage handoff. Reproduce failures and record commands. Keep old modes working and make rollback explicit. Send the owner the private comparison clips, error table, commit and remaining failures in plain English. Update NEXT.md, STATUS.md and README.md. Follow the owner review gate before leaving Milestone 4.
