# Cece · Nano Banana 3 Live2D + 2.5D Depth Studio

A Risograph-style witch character, generated as native RGBA layers with Nano Banana 3, rigged into a 19-bone Live2D-style puppet and placed inside a 5-plane window-portal 2.5D parallax scene. Everything runs in the browser.

![Preview: live view, 3D perception, character layer explode, scene depth explode](preview.jpg)

▶ Watch on X: [@CeceMakes](https://x.com/CeceMakes) — _post link: TBD_

## Architecture

- **Layers:** Nano Banana 3 outputs native RGBA, pixel-locked part layers (hat, head with 6 expressions, cloak, sleeves, hands, staff, bow, earrings, legs) plus scene planes.
- **Rig:** 19 bones with 2-bone IK and triangle-mesh skinning, so the cloth and limbs deform instead of sliding as rigid sprites.
- **Depth:** a 5-plane window-portal shadowbox (night sky, open-window room, Live2D focal plane, midground desk, foreground curtains) with per-plane parallax and lens blur.

## Run locally

```bash
python3 -m http.server 8765
# open http://localhost:8765/app/
```

## Controls

| Input | Action |
|---|---|
| `Mouse` | Parallax / look-at |
| `Click` | Wink / cast spell |
| `1`–`6` | Expressions |
| `S` | Skeleton + mesh overlay |
| `H` | Hop |

## Repo layout

- `app/`: the interactive web studio (`index.html`)
- `hero/`: character layers and perception maps
- `scene/`: background depth-plane layers
- `raw/`: the source character sheet
- `scripts/`: asset prep (`prep_assets.py`) and showcase renderer (`render_showcase.mjs`)

## Credits

- [pengx17/live2d-forge](https://github.com/pengx17/live2d-forge) (MIT): layered Live2D rigging approach
- [maobao-ai/banana3-25d-parallax](https://github.com/maobao-ai/banana3-25d-parallax) (MIT): Nano Banana 3 2.5D parallax approach
- Artwork generated with Google Nano Banana 3

## License

[MIT](LICENSE) © @CeceMakes
