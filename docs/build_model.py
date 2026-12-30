"""Makes docs/model.json: the V11 gripper, the brackets and a Vive Tracker as small meshes for the
animations in the guide. Shapes and places come from design/, nothing is typed in here.

Only needed again when a part in design/ changes. Needs two extra packages:
  pip install trimesh fast-simplification
  python docs/build_model.py
"""
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from fast_simplification import simplify
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
DESIGN = HERE.parent / "design"
FRAMES = json.loads((DESIGN / "frames_V11.json").read_text())
VIVE = json.loads((DESIGN / "frames_vive.json").read_text())["V11"]

# name in the guide: (files, link that carries them, colour, triangles to keep)
PARTS = {"base": (["Base_Bottom", "Base_Top"], "base", "#8d97a3", 9000),
         "saddle_right": (["Hand_Saddle_RightHand"], "base", "#6f7a86", 1800),
         "saddle_left": (["Hand_Saddle_LeftHand"], "base", "#6f7a86", 1800),
         "camera": (["Camera_Mount", "Camera_Cover"], "camera_mount", "#c3cad1", 3500),
         "cube": (["Marker_Cube"], "cube", "#f4f5f3", 900),
         "claw_right": (["Right_Finger", "Right_Tip", "Right_Nail"], "right_finger", "#aab3bc", 4000),
         "claw_left": (["Left_Finger", "Left_Tip", "Left_Nail"], "left_finger", "#aab3bc", 4000),
         "bracket_right": (["bracket/Vive_Mount_RIGHT_in_place.stl"], None, "#e2574c", 2600),
         "bracket_left": (["bracket/Vive_Mount_LEFT_in_place.stl"], None, "#e2574c", 2600),
         "tracker": (["meshes/vive_tracker_simple.stl"], None, "#3a3f47", 5000)}


def matrix(frame: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(frame["quaternion"]).as_matrix()
    T[:3, 3] = frame["position"]
    return T


def load(name: str) -> trimesh.Trimesh:
    if name.endswith(".stl"):
        return trimesh.load(DESIGN / name)
    part, _, hand = name.partition("Saddle_")                 # Hand_Saddle_V11_RightHand.stl
    file = f"{part}Saddle_V11_{hand}.stl" if hand else f"{name}_V11.stl"
    return trimesh.load(DESIGN / "meshes" / file)


def smaller(m: trimesh.Trimesh, keep: int) -> tuple:
    """Fewer triangles: corners closer than 0.4 mm become one, then flat areas are thinned out."""
    corners = m.triangles.reshape(-1, 3)
    _, where, n = np.unique(np.round(corners / 0.4).astype(int), axis=0, return_inverse=True, return_counts=True)
    v = np.zeros((len(n), 3))
    np.add.at(v, where.ravel(), corners)
    v, f = v / n[:, None], where.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    f = f[np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]]
    if len(f) <= keep:
        return v, f
    return simplify(v.astype(np.float32), f.astype(np.int32), target_count=keep, agg=4)


def packed(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """0.01 mm steps in 16 bits"""
    v = np.round(np.asarray(vertices) * 100)
    assert np.abs(v).max() < 32767 and len(v) < 65536
    return {"v": base64.b64encode(v.astype("<i2").tobytes()).decode(),
            "i": base64.b64encode(np.asarray(faces).astype("<u2").tobytes()).decode()}


def main() -> None:
    out, total = {"parts": {}, "markers": {}, "frames": {}}, 0
    for name, (files, link, colour, keep) in PARTS.items():
        meshes = []
        for f in files:
            m = load(f)
            if np.abs(m.vertices).max() < 1.0:       # the URDF meshes are in metres
                m.apply_scale(1000.0)
            if link:                                 # from the axes of the link to those of the base
                m.apply_transform(matrix(FRAMES["frames_in_base"][link]))
            m.merge_vertices()
            meshes.append(m)
        m = trimesh.util.concatenate(meshes)
        before = len(m.faces)
        v, f = smaller(m, keep)
        moved = np.abs(np.array([v.min(0), v.max(0)]) - m.bounds).max()
        assert moved < 0.6, f"{name}: the outside moved by {moved:.2f} mm"
        out["parts"][name] = {"c": colour, **packed(v, f)}
        total += len(f)
        print(f"{name:14s} {before:6d} -> {len(f):5d} triangles, box {np.round(m.bounds, 1).tolist()}")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = FRAMES["marker_ids"]["black_mm"]
    for hand in ("right_gripper", "left_gripper"):
        for face, i in FRAMES["marker_ids"][hand].items():
            bits = cv2.aruco.generateImageMarker(dictionary, i, 6) < 128      # 6 x 6 cells, True = black
            out["markers"][i] = {"hand": hand.split("_")[0], "face": face[5:],
                                 "rows": ["".join("1" if b else "0" for b in row) for row in bits]}
    faces = [k for k in FRAMES["frames_in_base"] if k.startswith("cube_")]
    out["frames"] = {k[5:]: np.round(matrix(FRAMES["frames_in_base"][k]).T.ravel(), 6).tolist() for k in faces}
    out["cube"] = FRAMES["frames_in_base"]["cube"]["position"]
    out["tracker"] = {h.split("_")[0]: np.round(matrix(VIVE[h]["tracker_in_base"]).T.ravel(), 6).tolist()
                      for h in ("right_gripper", "left_gripper")}
    out["side"] = side
    out["jaw_x"] = FRAMES["frames_in_base"]["right_finger"]["position"][0]
    (HERE / "model.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"docs/model.json: {total} triangles, {(HERE / 'model.json').stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
