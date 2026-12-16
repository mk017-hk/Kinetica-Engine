# Codex brief • natural-looking hands on the 3D player

Prompt for Codex. The owner asked for finger motion and chose the cheap option:
natural-looking hands driven by GEM-X's own hand pose, not real finger tracking.

```text
You are taking over one feature in Kinetica Engine (github.com/mk017-hk/Kinetica-Engine):
give the 3D player in kinetica_preview finger bones and drive them from GEM-X's finger
rotations, so the hands curl and relax naturally instead of staying rigid paddles.
The owner's words: "Do the natural-looking hands now". This is not finger tracking.

READ FIRST
- HANDOFF.md, CLAUDE_HANDOFF.md, NEXT.md (the "Finger motion handed to Codex" and
  "C5 checkpoint" sections), STATUS.md (C4 and C5 sections) and
  assets/player_model/README.md.
- Branch: claude/m4-native-motion (C5 is the latest stage). Work on a new branch made
  from it, e.g. codex/fingers, in small commits.

RULES (binding)
- Every commit's author and committer is mk017-hk <79201043+mk017-hk@users.noreply.github.com>.
  No co-author trailers and no signing. Do not merge main. Don't open PRs unless the owner asks.
- Never commit video, model weights, footage extracts or derived motion. The only GLBs
  in Git are the two in assets/player_model; you may update player_rigged.glb when the
  rig tool changes. Footage stays private (the owner's Drive or local scratch).
- No new models or weights for this task. No fake progress: every claim needs a test or a
  repeatable run. Label the result honestly in the preview ("estimated hand pose, not
  tracked" or similar).
- Leave Phase 3 (diffusion, style, Studio GUI), Milestone 3 and Blender alone. Making the
  player work outside Kinetica (Unreal, stock glTF viewers) is deferred by the owner.
- Don't change Kinetica's 22-joint core skeleton (core/Types.h), the BVH/JSON exports or
  the C5 BodySolver's 22-joint problem. Fingers are a player-model/preview feature.
- Stop and ask before anything that costs money, needs a login or needs data we don't have.
- Explain results to the owner in plain English. They are new to C++ and ML.

WHAT IS ESTABLISHED (measured by Claude Code, 16 December 2026)
- GEM-X already outputs finger joints. SOMA has 19 per hand: HandThumb1-3 and
  HandIndex/Middle/Ring/Pinky1-4, plus an End point per finger (names in
  tools/rig/native.py). They are in every motion.json, inside soma_incam.body_pose
  (76 joints x 3 axis-angle values), and the native playback in kinetica_preview already
  carries all 77 SOMA world rotations per frame (NativePlayback / uprightRotation).
- They barely move. Over three clips each finger joint varies by only about 4 degrees
  over time (mean bend 21-28 degrees, worst frame-to-frame change 6-14 degrees).
  Right Index1 bends only 4-10 degrees even while the subject points a finger at their
  lips. So expect a plausible relaxed hand that shifts a little, not real gestures.
- The player mesh (assets/player_model/player.glb, part "Arms") has properly modelled
  hands: five separate fingers, modelled straight and slightly spread, pointing down,
  palms facing the thighs, thumb forward (+Z). About 1,500 vertices and 2,850 triangles
  per hand.
- The rig has 22 joints and ends at the wrists. The rig tool places LeftHandEnd and
  RightHandEnd about 21 cm past the wrist, which is past the fingertips.
- C4 transfer already supports richer target rigs: RigProfile/RotationTransfer
  (kinetica/include/Kinetica/skeleton/RigProfile.h) take any target joint list, and its
  tests cover extra and missing fingers. The blocker is PlayerModel
  (kinetica/tools/PlayerModel.h/.cpp), which is hard-wired to std::array<..., JOINT_COUNT>.

SUGGESTED APPROACH (change it if you find better)
1. Rig tool (tools/rig_player_model.py): find each finger on the hand mesh (for
   example, cut the hand at increasing depth along the hand axis until the four fingers
   become separate connected pieces; the thumb branches off earlier on the +Z side).
   Place 3 joints per finger along each finger's own axis, with sensible phalanx
   proportions, plus an end point at the tip. That gives 15 finger joints per hand,
   parented to the Hand joint and named so they link to SOMA (e.g. LeftHandIndex1-3
   following SOMA Index2-4; thumb 1-3 following SOMA Thumb1-3). Split each finger
   vertex's existing Hand weight across its finger bones with smooth blends at the
   knuckles; leave every non-hand vertex's weights untouched. Keep 4 weights per vertex
   and keep the fitted-kit tag/behaviour (asset.extras.kineticaSkin = fitted-kit-v1)
   working.
2. PlayerModel: accept the extra joints after the 22 Kinetica ones (by name, parent
   inside the hand), include them in rigProfile() so nativeTransfer() links them to
   SOMA, and pose and skin them. Keep the 22-joint API and every existing output for
   models without fingers.
3. Preview: after C5 changes the hand, keep each finger's turn relative to its hand
   (G'_finger = G'_hand * G_hand^T * G_finger) so fingers ride along with the solved
   hand. C2 (position-based) playback can leave fingers at rest.
4. Tests (C++ and Python): finger detection on a synthetic hand; weights sum to 1;
   only hand vertices changed; a model without fingers still loads and gives
   byte-identical output; a known finger curl bends the right finger the right way;
   finger links keep their length; left/right not swapped.

ACCEPTANCE (show the owner evidence, then stop for review)
- hm_tests and the Python tests pass. Rebuilding player_rigged.glb from player.glb with
  the committed tool reproduces the committed file.
- Real runs, both with --pose native --mesh-views on, and with --solve on:
  - Arsenal clip 3: AFC-MF-03_extended.mp4 + AFC-MF-03_native_motion.json in the
    owner's Drive folder "Kinetica mesh stretch (private)".
  - No. 42: No42_native_motion.json there, with the full match video.
  Plus any close-up clip the owner gives you; ask them for their own phone clip of a
  crouch with a finger to the lips, which is the best hand test so far.
- Close-up renders of both hands at rest and in a curled frame: no torn webbing,
  no fingers passing through each other or the palm, no visible stretch at the knuckles.
- Body numbers unchanged within noise: rig_stretch p95, thickness, the C5 record and
  check_preview.py --native all as before; time per frame within about 10%.
- Update README.md, STATUS.md and NEXT.md to match reality, and
  assets/player_model/README.md for the new bones.
```
