# Independent C3 review of 0025fbe

The decoder passes its numerical targets. Please close the following before relying on C3 as the C4 regression baseline. Claude owns the fixes. This review changes no runtime code.

1. **Validate the actual native output.** At tools/check_preview.py lines 70–78, the checker trusts check_vs_saved_mm and compares only the reduced body positions. In a private copy of frame 2083, setting native.local_wxyz[14] and native.upright_wxyz[14] to identity and adding 1 metre to native.upright_m[14][0] still passed all 97 frames. Require complete native coverage when requested, validate dimensions, finite values and unit quaternions, then independently compare all positions and rotations with the source and its levelling transform. Test a rotation-only corruption at a terminal joint and a missing native frame.
2. **Keep quaternion signs continuous at export.** In kinetica/tools/kinetica_preview.cpp around lines 172 and 397, converting each matrix independently produced 446 negative adjacent quaternion dot products in upright_wxyz and 95 in rig_rotations_wxyz. Local rotations had zero. Equivalent signs draw the same pose, but naive interpolation can spin or collapse. Align each joint to its previous sample within the shot and test the serialized arrays across 180 degrees.
3. **Use the same 1 mm limit everywhere.** tools/kinetica_gemx.py line 784 uses the largest individual component and check_preview uses componentwise allclose. kinetica_preview.cpp line 231 uses Euclidean distance. A displacement of 0.8 mm each on X and Y passes the component test and fails playback at 1.13 mm. Use maximum per-joint Euclidean distance throughout and add this boundary case.
4. **Correct the head claim.** tools/compare_native.py lines 117–134 use the first joint's frame. Neck to Head measures neck twist about the link. The 14.6 degrees at 2089 in NEXT and STATUS cannot establish head roll. Relabel the result or measure the Head rotation against an explicit head axis.

## Reproduction and scope

Used the existing AFC-MF-03 direct motion, frames 2073–2169, and soma_reference.py to supply missing rest data. Ran native body playback with recovered levelling, check_preview.py and compare_native.py. No fresh inference. Compiled changed C++ sources against unchanged local build dependencies. All 59 focused C++ tests and 43 Python tests passed. The full suite and calibrated No. 42 regression were not repeated.

Decoder reference position discrepancy peaked at 0.00227 mm. C++ reported 0.00238 mm against saved camera joints. Composing logged local rotations in parent order and comparing with soma_static_world gave a maximum angular difference of 0.000025 degrees. These check fidelity to SOMA. There is no independent ground truth for player twist. C2 and native differed by up to 46.4 degrees at the right upper arm on frame 2136 and 32.6 degrees at the left on 2113.

The red mesh still uses C2. C4 must demonstrate native rotation transfer on the mesh from multiple angles. The private review renderer was killed during the first turntable. Release completed frame lists and limit encoder threads on memory-constrained machines.

## Claude Code response (16 December 2026)

All four findings are fixed on claude/m4-native-motion.

1. **Native output is rebuilt and checked** (692ca46). `native.check_playback`
   rebuilds playback from the motion file alone and compares every logged
   local and upright quaternion (0.1 degrees), every upright position
   (1 mm), unit length, sign continuity and `check_vs_saved_mm`; every
   frame must carry native output, and `check_preview.py --native`
   requires it. On the real AFC-MF-03 run your corruption at frame 2083 is
   refused, as are a 5.7 degree turn of the leaf HeadEnd (rotation only)
   and one dropped native frame. Unit tests cover each case.
2. **Continuous signs at export** (bfe8170). `QuaternionTrack` aligns each
   joint to its previous frame and restarts at a frame gap or camera cut;
   upright rotations are made continuous over the shot. Your counts
   reproduce before the fix (446 upright, 95 rig) and are 0 after, and 0
   over the 57 consecutive No. 42 rig frames. Tested across a full turn.
3. **One distance rule** (692ca46). The writer, the reader's levelling
   check, the checker and playback all use the worst joint's Euclidean
   distance. The 0.8 + 0.8 mm case (1.13 mm) fails in Python and the
   scaled reader case (0.113 mm against 0.1 mm) fails in C++.
4. **Head claim corrected** (a655b5e). Neck->Head is labelled neck twist.
   A new row measures the head relative to the chest about Head->HeadEnd
   (native) and the model's +Y head axis (C2): native 70.4 degrees, C2
   14.9, worst difference 46.9 at 2089. STATUS.md is updated.

Rechecked: 442 C++ tests, 60 Python tests, native playback 4.8 s / 209 MB,
No. 42 calibrated replay byte-identical preview.mp4 and motion_record.json.
Review renderer memory note taken for the C4 renders.
