# Codex brief • mesh stretch on the posed player

Prompt for Codex. The owner looked at the latest result (commit db562bc) and
says the stretching is "still really bad".

```text
You are taking over one problem in Kinetica Engine (github.com/mk017-hk/Kinetica-Engine):
the 3D player mesh still stretches and tears badly when it is posed with GEM-X native
rotations. The owner looked at the latest result and says it is "still really bad".
Fix it properly. Reaching the target numbers is not enough; it has to look right.

READ FIRST
- HANDOFF.md, CLAUDE_HANDOFF.md, NEXT.md (the "Rig re-weighting checkpoint" and
  "After-C4 fixes checkpoint" sections) and STATUS.md (the "After C4" section).
- Branch: claude/m4-native-motion, head db562bc. Work on a new branch made from it,
  e.g. codex/mesh-stretch, in small commits.

RULES (binding)
- Every commit's author and committer is mk017-hk <79201043+mk017-hk@users.noreply.github.com>.
  No co-author trailers and no signing. Do not merge main. Don't open PRs unless the owner asks.
- Never commit video, model weights, footage extracts or derived motion. The
  only GLBs in Git are the two in assets/player_model; you may update
  player_rigged.glb when the rig tool changes.
- Licences: only code and weights we could ship commercially. No Ultralytics/AGPL.
  Record any new model or data in MODELS.md.
- No fake progress. Every claim needs a test or a repeatable run. Don't hide
  artefacts with display-only smoothing.
- Leave Phase 3 (diffusion, style, Studio GUI), Milestone 3 and Blender alone.
- Stop and ask before anything that costs money, needs a login or needs data we don't have.
- Explain results to the owner in plain English. They are new to C++ and ML.

HOW THE MESH IS POSED NOW
- tools/rig_player_model.py turns the static player.glb into player_rigged.glb:
  1. It places the 22 Kinetica joints from SOMA proportions.
  2. It computes bone-heat skin weights (Baran & Popović), seeded by the nearest
     visible bone.
  3. Recent clean-up steps:
     - the spine joints are straightened onto the hips-to-neck line;
     - unwrap_limbs: clothing follows a limb only where it wraps >= 9 of 12
       directions round it;
     - limit_limb_reach: limb weight fades 5-15 cm along the surface;
     - smooth_on_surface: 8 cm Laplacian blur;
     - each vertex keeps its top 4 weights (glTF limit).
- kinetica/tools/PlayerModel.{h,cpp}: C4 rotation transfer (native SOMA rotations
  -> player bones, G = delta_source * Q * M) and skinning. Dual quaternions are the
  default; --skinning linear gives the old linear blend.
- Each frame of kinetica_preview logs rig_stretch {median, p95, max, worst_joint}
  and rig_thickness {median, p5, min}.

CURRENT NUMBERS (median over frames of the per-frame P95 edge stretch)
- AFC-MF-03 native, body-only: 9.0% (worst frame 11.3%), worst edge 2.70x,
  shared-skin thickness p5 0.776. The old rig was 17.9% / 3.65x.
- No. 42 calibrated native: 7.3% / 1.23x. The old rig was 14.1% / 2.06x.
- The worst areas left are the shirt front/chest, the shoulders and the shorts
  near the hands/thighs.
  - At AFC-MF-03 frame 2124, 2.7% of triangles stretch more than 30%.
  - Neighbouring shirt vertices keep different arm bones in their top 4
    (0.12-0.25 arm weight at the chest).

ALREADY TRIED, DIDN'T HELP ENOUGH
- More blur: stretch keeps falling, but joints thin out (0.68 at 12 cm).
- Applying the limb reach after the blur.
- Iteratively re-cutting the top 4 so neighbours agree.
- A Euclidean reach falloff made things worse (10.8x).

LIKELY ROOT CAUSES TO INVESTIGATE (check each one, measure, don't assume)
1. Weights authored per piece on a layered outfit. The shirt and shorts are
   separate shells over the body skin with much coarser triangles (2.7-3.4 cm
   vs 0.7 cm). Consider robust skin-weight transfer: copy weights from the
   SOMA body mesh (Apache-2.0, it ships its own skin weights) or from the
   player's own body-skin layer onto the clothing by closest point, with
   inpainting where the match is poor. See Abdrashitov et al. 2023, "Robust
   Skin Weights Transfer via Weight Inpainting". Check the licence of
   anything you use.
2. Joint placement. Check the shoulder, upper-arm and hip joint centres against
   the mesh (and against SOMA's proportions). A badly placed shoulder pivot
   tears the chest and armpit whatever the weights are.
3. Rest-pose mismatch. The player is in a T/A pose about 85 degrees from SOMA's
   arms-down pose. Verify that the transfer (Q, M) doesn't add twist or roll at
   the shoulders and upper legs. Compare each player bone's twist with SOMA's
   per frame.
4. Pose quality. Check whether the worst frames are physically plausible GEM-X
   poses, or have joint-limit violations, self-intersection (hand inside thigh)
   or twist flips. If they do, report it; don't hide it in the mesh.
5. Missing helper bones. If shoulders and hips still collapse once the weights
   are right, propose a twist/helper-bone or corrective scheme and explain the
   cost before building it.

DELIVERABLES
- A fix in the rig tool and/or PlayerModel, with unit tests (Python: tools/
  test_rig_player_model.py; C++: kinetica/tests/test_player_model.cpp). Each test
  must fail if the fix is removed.
- Before/after on AFC-MF-03 native and No. 42 calibrated native:
  - stretch, thickness and worst edge;
  - triangles over 30% at the worst frames;
  - side-by-side renders of the 4 worst frames plus a short mesh_views.mp4
    (--mesh-views on). Keep these private; don't commit them.
- Targets:
  - median P95 stretch under 5%;
  - worst edge under 1.5x;
  - thickness p5 at least 0.85;
  - no visible tearing at the shoulders, chest or shorts in the renders.
  If you can't hit them, say why with evidence.
- All checks pass:
  - build/bin/hm_tests run from the repo root;
  - python -m unittest tools.test_fast_preview tools.test_joint_gaps
    tools.test_kinetica_gemx tools.test_native_motion tools.test_rig_player_model;
  - tools/check_preview.py --native on both runs.
- Keep README.md, STATUS.md and NEXT.md matching reality. Add a checkpoint to
  NEXT.md. Push, then stop and show the owner the evidence before starting
  anything else.

COMMANDS
  python3 tools/rig_player_model.py assets/player_model/player.glb NEW_rigged.glb
  build/bin/kinetica_preview CLIP OUT --motion MOTION.json --player-model assets/player_model/player_rigged.glb --pose native [--mesh-views on]
  No. 42: add --camera lines --workers 1
  python3 tools/check_preview.py OUT --motion MOTION.json --native
```

Player model: `assets/player_model/player.glb` (as supplied) and
`player_rigged.glb` (rebuilt with the rig tool at 68cf6d6; byte-identical to
the rig measured above) are on this branch. See that folder's README: testing
only, not for redistribution. The Arsenal clips (AFC-MF-03) and No. 42 match
video are not in Git: the club's permission covers training, not publishing
in a public repository, and clip 3 is 191 MB, over GitHub's 100 MB file
limit. They are in the owner's Google Drive, folder "Kinetica mesh stretch
(private)": the extended clip 3, both native motion files, and a README.txt
naming the full source videos they refer to and the exact run commands.
