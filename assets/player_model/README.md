# Test player model

- `player.glb`: the owner's textured footballer model, as supplied.
- `player_rigged.glb`: a fitted kit and 54 joints (22 body joints, 30 finger joints and two forearm twist helpers). Rebuild to a fresh path with
  `python3 tools/rig_player_model.py assets/player_model/player.glb /tmp/rebuilt.glb`.

Used with the rights holder's written permission, **for testing only**. It is
not licensed for commercial use, for any game, or for redistribution, and it is
not covered by the repository's code licence.

Try it:

```bash
./build/bin/kinetica_preview VIDEO OUT --motion motion.json \
    --player-model assets/player_model/player_rigged.glb --pose native --skinning dq --solve on --mesh-views on
```

The kit profile tapers the upper ends of the arm and leg meshes, raises
the inseam and binds each sleeve and shorts leg separately. The source
file stays intact. The fitted GLB opts in with
`asset.extras.kineticaSkin = fitted-kit-v1`. Keep this tag when moving
the model. A stock glTF viewer uses the bone weights alone and cannot
reproduce the corrected poses. The solver currently runs in Kinetica's
C++ preview. An Unreal runtime would need the same solve or baked geometry.

The rig builder separates each digit by mesh connectivity, places three
joints and a tip on its axis and blends up to four weights per vertex.
The thumb follows SOMA segments 1–3 and the other fingers follow 2–4.
Forearm helpers take 64% of the roll partway down the arm. The wrist receives
the full orientation. A legacy 22-joint model still uses the body path.
See the main README for evidence labels and the optional image fit.
