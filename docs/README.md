# docs: what GUIDE.html is made of

| File | What it is |
|---|---|
| `guide_src.html` | the words of the guide. Edit this, never `GUIDE.html` |
| `guide_anim.js` | the moving pictures: a small 3D engine without any library, and ten scenes |
| `model.json` | the V11 gripper, brackets and tracker as small meshes, with the true marker places. Made by `build_model.py` from `design/` |
| `stop_codes.json` | every STOP word: what it means, what to do |
| `red_lines.json` | every red line: a piece of its text in the code, how it looks, what it means, what to do |
| `img/` | pictures of the guide and the GIFs of the main `README.md` |
| `build_guide.py` | puts all of this into one file, `GUIDE.html` |
| `check_anim.py` | draws every step of every scene in Chrome and checks it |

After a change:

```bash
python docs/build_guide.py --check      # build; every command, STOP word and red line must agree with the code
python docs/check_anim.py               # all scenes draw; the markers are read back from the pictures
python docs/check_anim.py --gifs        # only if a scene of the README changed
python docs/build_model.py              # only if a part in design/ changed; needs trimesh and fast-simplification
```

`check_anim.py` needs Chrome or Chromium. It checks that:

- each marker in step 2 has the right number, sits on the right side and has its marked edge where the words say, for both grippers;
- the `layout` movement shows all eight pairs of neighbouring sides;
- all 30 poses show at least two markers;
- the board fills all 12 fields of the picture, by the same rule as `calib_camera.py`;
- both ruler directions would be accepted by `check_still.py`.

The pictures show how to do a step. They are not a measurement, and room, table and stand are only examples.
