# Test player model

- `player.glb`: the owner's textured footballer model, as supplied.
- `player_rigged.glb`: the same model with Kinetica's 22-joint skeleton, made with
  `python3 tools/rig_player_model.py assets/player_model/player.glb assets/player_model/player_rigged.glb`.

Used with the rights holder's written permission, **for testing only**. It is
not licensed for commercial use, for any game, or for redistribution, and it is
not covered by the repository's code licence.

Try it:

```bash
./build/bin/kinetica_preview VIDEO OUT --motion motion.json \
    --player-model assets/player_model/player_rigged.glb
```
