# Codex brief • realistic hands and wrists on the 3D player

Prompt for Codex. The owner asked for finger motion, then: "i also want realistic hand
and wrist movements". Test clips are in the owner's Drive folder
"Kinetica hands (private)" (the owner gives you the link; never put it in Git).

```text
You are taking over one feature in Kinetica Engine (github.com/mk017-hk/Kinetica-Engine):
realistic hand and wrist movement on the 3D player in kinetica_preview. The player has
no finger bones today and its wrists only follow GEM-X's hand joint. The owner wants
fingers that move, and hands and wrists that move like a real person's.

READ FIRST
- HANDOFF.md, CLAUDE_HANDOFF.md, NEXT.md (the "Hands and wrists handed to Codex" and
  "C5 checkpoint" sections), STATUS.md (C4 and C5 sections), MODELS.md, FOOTAGE.md and
  assets/player_model/README.md.
- README.txt in the Drive folder "Kinetica hands (private)": what each clip and motion
  file is, the exact commands and seeds used, and a phone-timing quirk.
- Branch: claude/m4-native-motion (C5 is the latest stage). Work on a new branch made
  from it, e.g. codex/hands, in small commits.

RULES (binding)
- Every commit's author and committer is mk017-hk <79201043+mk017-hk@users.noreply.github.com>.
  No co-author trailers and no signing. Do not merge main. Don't open PRs unless the owner asks.
- Never commit video, model weights, footage extracts, derived motion or renders of the
  footage, and never put Drive links in Git. The only GLBs in Git are the two in
  assets/player_model; you may update player_rigged.glb when the rig tool changes.
- Licences: only code and weights we could ship in a commercial game. No Ultralytics or
  other AGPL code or weights. For any new model, check the licence of the code, the
  weights and the training data, and record source, licence and training data in
  MODELS.md before using it. Add it to tools/download_models.py; never commit weights.
  If a licence or its training data is unclear, stop and ask the owner.
- No fake progress. Nothing in the main path may quietly return empty or synthetic
  results; if a model is missing, stop with a clear error. Don't invent gestures. Any
  procedural motion (e.g. wrist follow-through) must be opt-in, labelled in the preview
  and logged. Every claim needs a test or a repeatable run.
- Leave Phase 3 (diffusion, style, Studio GUI), Milestone 3 and Blender alone. Making the
  player work outside Kinetica (Unreal, stock glTF viewers) is deferred by the owner.
- Don't change Kinetica's 22-joint core skeleton (core/Types.h) or the BVH/JSON exports.
  Fingers and extra wrist/forearm bones are a player-model/preview feature.
- Must still run on an Apple Silicon Mac mini (CPU, CoreML where available) and on
  Windows. GPU optional.
- Stop and ask before anything that costs money, needs a login or needs data we don't have.
- Explain results to the owner in plain English. They are new to C++ and ML.

WHAT IS ESTABLISHED (measured by Claude Code, 16 December 2026)
- GEM-X already outputs finger joints. SOMA has 19 per hand: HandThumb1-3 and
  HandIndex/Middle/Ring/Pinky1-4, plus an End point per finger (names in
  tools/rig/native.py). They are in every motion.json, inside soma_incam.body_pose
  (76 joints x 3 axis-angle values), and the native playback in kinetica_preview already
  carries all 77 SOMA world rotations per frame (NativePlayback / uprightRotation).
- GEM-X's fingers barely move. Over three clips each finger joint varies by only about
  4 degrees over time (mean bend 21-28 degrees, worst frame-to-frame change 6-14
  degrees). Right Index1 bends only 4-10 degrees even while the subject points a finger
  at their lips. Driving fingers from GEM-X alone gives a relaxed hand, not realistic
  hands. Realistic hands need real evidence from the picture.
- How big the hands are: in broadcast footage (No. 42, Arsenal clip 3) a hand is about
  10-20 px; in the owner's phone clip and the Arsenal training clip, much larger
  (close-up at the end of the phone clip).
- The player mesh (assets/player_model/player.glb, part "Arms") has properly modelled
  hands: five separate fingers, modelled straight and slightly spread, pointing down,
  palms facing the thighs, thumb forward (+Z). About 1,500 vertices and 2,850 triangles
  per hand.
- The rig has 22 joints and ends at the wrists. There is no forearm twist bone, so all
  wrist twist is taken at the wrist. The rig tool places LeftHandEnd and RightHandEnd
  about 21 cm past the wrist, which is past the fingertips.
- C4 transfer already supports richer target rigs: RigProfile/RotationTransfer
  (kinetica/include/Kinetica/skeleton/RigProfile.h) take any target joint list, and its
  tests cover extra and missing fingers and a forearm twist bone taking a share of the
  hand's twist (JointLink::twistOf / twistShare). The blocker is PlayerModel
  (kinetica/tools/PlayerModel.h/.cpp), which is hard-wired to std::array<..., JOINT_COUNT>.
- C5 (kinetica/src/skeleton/BodySolver.cpp) has wrist limits (Hand: swing 60/80,
  twist 25/40 degrees, soft/hard) and a loose elbow sideways limit because of the rig's
  rest arm roll; read the comments there.

WHAT TO BUILD (change the approach if you find better)
1. Finger and wrist bones. Rig tool (tools/rig_player_model.py): find each finger on the
   hand mesh (for example, cut the hand at increasing depth along the hand axis until
   the four fingers become separate connected pieces; the thumb branches off earlier on
   the +Z side). Place 3 joints per finger along each finger's own axis with sensible
   phalanx proportions, plus a tip end point: 15 finger joints per hand, parented to the
   Hand joint and named so they link to SOMA (e.g. LeftHandIndex1-3 following SOMA
   Index2-4; thumb 1-3 following SOMA Thumb1-3). Add a forearm twist bone per arm so
   wrist twist spreads along the forearm instead of wringing the wrist. Split weights
   smoothly; leave every vertex outside the forearm and hand untouched. Keep 4 weights
   per vertex and keep the fitted kit working (asset.extras.kineticaSkin = fitted-kit-v1).
2. PlayerModel: accept the extra joints after the 22 Kinetica ones (by name, parent in
   the arm), include them in rigProfile() so nativeTransfer() links them to SOMA, and
   pose and skin them. Keep the 22-joint API and every existing output for models
   without them.
3. Realistic wrists: anatomical wrist limits (flexion/extension, radial/ulnar deviation)
   with forearm pronation/supination handled by the forearm, not the wrist. Check
   GEM-X's wrist angles on all clips against those ranges and report how often they
   are outside them. After C5 changes the hand, keep each finger's turn relative to its
   hand (G'_finger = G'_hand * G_hand^T * G_finger).
4. Real hand evidence where the hands are visible. Find a hand or whole-body keypoint
   model that meets the licence rule (e.g. RTMPose/RTMW whole-body or a hand landmark
   model; check code, weights and training data). Run it on hand crops from the
   followed player's wrists. When a hand is big enough and confident, fit the finger and
   wrist rotations to its 2D points (on top of GEM-X's pose, with joint limits and
   frame-to-frame smoothing); otherwise use GEM-X's hand pose and blend smoothly between
   the two. Log per hand per frame whether it was "tracked" or "estimated", and show it
   in the preview. If no model passes the licence check, stop at step 3 and report.
5. Tests (C++ and Python): finger detection on a synthetic hand; weights sum to 1; only
   arm and hand vertices changed; a model without fingers still loads and gives
   byte-identical output; a known finger curl bends the right finger the right way; the
   twist bone takes its share; links keep their length; left/right not swapped; the
   wrist stays within its limits; a missing hand model stops with a clear error.

ACCEPTANCE (show the owner evidence, then stop for review)
- hm_tests and the Python tests pass. Rebuilding player_rigged.glb from player.glb with
  the committed tool reproduces the committed file.
- Real runs with --pose native --solve on --mesh-views on, on every clip in
  "Kinetica hands (private)" and on Arsenal clip 3 and No. 42 (in "Kinetica mesh stretch
  (private)"). The best hand test is the owner's phone clip, frames about 260-282, a
  crouch with a finger to the lips.
- Evidence the hands now match the video: hand keypoint error in pixels on frames where
  hands are visible, before and after; side-by-side close-ups of video and 3D hand on
  the crouch frames; the share of frames tracked vs estimated.
- Close-up renders of both hands and wrists at rest and in strong poses: no torn
  webbing, no fingers through each other or the palm, no candy-wrapper wrist, no visible
  stretch at the knuckles.
- Body numbers unchanged within noise: rig_stretch p95, thickness, the C5 record and
  check_preview.py --native all as before. Report time per frame; if the hand model
  adds a lot, say how much and make it switchable.
- Update README.md, STATUS.md, NEXT.md, MODELS.md (any new model) and
  assets/player_model/README.md to match reality.
```
