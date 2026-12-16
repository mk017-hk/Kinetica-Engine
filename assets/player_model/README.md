# Test player model

- `player.glb`: the owner's textured footballer model, as supplied.
- `player_rigged.glb`: a fitted kit and Kinetica’s 22-joint skeleton. Rebuild to a fresh path with
  `python3 tools/rig_player_model.py assets/player_model/player.glb /tmp/rebuilt.glb`.

Used with the rights holder's written permission, **for testing only**. It is
not licensed for commercial use, for any game, or for redistribution, and it is
not covered by the repository's code licence.

Try it:

```bash
./build/bin/kinetica_preview VIDEO OUT --motion motion.json \
    --player-model assets/player_model/player_rigged.glb --pose native --skinning dq
```

The kit profile tapers the upper ends of the arm and leg meshes, raises
the inseam and binds each sleeve and shorts leg separately. The source
file stays intact. The fitted GLB opts in with
`asset.extras.kineticaSkin = fitted-kit-v1`. Keep this tag when moving
the model. A stock glTF viewer uses the bone weights alone and cannot
reproduce the corrected poses. The solver currently runs in Kinetica's
C++ preview. An Unreal runtime would need the same solve or baked geometry.
