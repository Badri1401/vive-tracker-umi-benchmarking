#!/usr/bin/env python3
"""Builds gripper_model.json for the live tracker's /gripper page: the CAD gripper, the design marker places,
and, if view_solution.json exists, the measured marker places and the head camera. Run with the project's python.
All gripper geometry is in the tracker's frame, metres."""
import json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parent.parent
OUT = Path.home() / "libsurvive/tools/live_tracker/gripper_model.json"
sys.path.insert(0, str(PROJECT))
from scipy.spatial.transform import Rotation as Rot
from vb import cube_pose, geom, rig as R
from vb.vive_io import load_vive


def stl(path):
    data = path.read_bytes()
    n = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * n:
        raise SystemExit(f"{path} is not a binary STL")
    rec = np.frombuffer(data, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), n, 84)
    v = rec["v"].reshape(n, 3, 3).astype(float)
    return v / 1000 if np.abs(v).max() > 1 else v          # some parts are in mm


def simplify(tri, cell):
    """Vertex clustering: every corner moves to its cell's mean; flat and repeated triangles go."""
    pts = tri.reshape(-1, 3)
    _, idx = np.unique(np.floor(pts / cell).astype(int), axis=0, return_inverse=True)
    mean = np.zeros((idx.max() + 1, 3))
    np.add.at(mean, idx, pts)
    mean /= np.bincount(idx)[:, None]
    f = idx.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, keep = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return mean, f[keep]


def move(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


def origin(el):
    T = np.eye(4)
    o = None if el is None else el.find("origin")
    if o is not None:
        T[:3, :3] = Rot.from_euler("xyz", [float(a) for a in o.get("rpy", "0 0 0").split()]).as_matrix()
        T[:3, 3] = [float(a) for a in o.get("xyz", "0 0 0").split()]
    return T


def main():
    rig = R.load_rig(PROJECT / "rig.json")
    urdf = ET.parse(PROJECT / "design/umi_v11_handheld.urdf").getroot()
    joints = {j.find("child").get("link"): origin(j) for j in urdf.findall("joint")}
    model = {"hands": {}, "camera": None}
    sol_file = TOOLS / "view_solution.json"
    sol = json.loads(sol_file.read_text()) if sol_file.is_file() else None
    X = np.array(sol["X"]) if sol and "X" in sol else np.eye(4)     # libsurvive tracker frame <- CAD mount frame
    for hand, name in (("right", "R"), ("left", "L")):
        T_Tr_B = X @ geom.inv(rig.T_B_G_cad(hand))
        parts = []
        for link in urdf.findall("link"):
            for vis in link.findall("visual"):
                f = vis.find("geometry/mesh").get("filename")
                if "Hand_Saddle" in f:
                    f = f"meshes/Hand_Saddle_V11_{'Right' if hand == 'right' else 'Left'}Hand.stl"
                T = joints.get(link.get("name"), np.eye(4)) @ origin(vis)
                parts.append((link.get("name"), PROJECT / "design" / f, T_Tr_B @ T))
        parts.append(("bracket", PROJECT / f"design/bracket/Vive_Mount_{hand.upper()}_in_place.stl", T_Tr_B))
        parts.append(("tracker", PROJECT / "design/meshes/vive_tracker_simple.stl", X))
        meshes = []
        for part, path, T in parts:
            v, f = simplify(stl(path), 0.006 if part == "base_link" else 0.004)
            v = move(T, v)
            meshes.append({"part": part, "v": np.round(v, 4).tolist(), "f": f.tolist()})
        design = []
        for i in rig.ids(hand):
            T = T_Tr_B @ rig.T_B_Q @ rig.T_Q_M(hand, i)
            design.append({"id": i, "face": rig.face(i), "c": np.round(move(T, cube_pose.marker_corners(rig.side_m(i))), 4).tolist()})
        model["hands"][name] = {"meshes": meshes, "design": design, "measured": []}
        t = next(m for m in meshes if m["part"] == "tracker")
        print(name, "triangles:", sum(len(m["f"]) for m in meshes), "| tracker mesh size (m):",
              np.ptp(np.array(t["v"]), 0).round(3).tolist())

    if sol:
        for i, m in sol["markers"].items():
            name = "R" if m["hand"] == "right" else "L"
            c = move(np.array(m["T_Tr_M"]), cube_pose.marker_corners(rig.side_m(int(i))))
            model["hands"][name]["measured"].append(
                {"id": int(i), "face": m["face"], "c": np.round(c, 4).tolist(), "on_face": m.get("on_face"),
                 "roll_deg": m.get("roll_deg"), "residual_mm": round(m["residual_mm"], 1), "n": m["sightings"]})
        # load_vive() gives the z-up world, the same as the dashboard's
        T = np.array(sol["T_W_C"])
        ref = load_vive(Path(sol["take"]) / "vive", rig)
        ref = ref["reference"]
        at_solve = geom.mean_pose(ref.T_W_X[ref.ok])
        model["camera"] = {"T": np.round(T, 5).tolist(), "cam_tracker_at_solve": np.round(at_solve[:3, 3], 4).tolist(),
                           "fit_typical_mm": round(sol["fit_typical_mm"], 1), "fit_p90_mm": round(sol["fit_p90_mm"], 1)}
    # the printed pattern of every marker: 6 x 6 cells with the black border, row 0 = top of the print, 1 = white
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, str(rig.dictionary))
                                          if isinstance(rig.dictionary, str) else cv2.aruco.DICT_4X4_50)
    model["bits"] = {i: (cv2.aruco.generateImageMarker(d, i, 6) > 127).astype(int).tolist()
                     for h in ("right", "left") for i in rig.ids(h)}
    OUT.write_text(json.dumps(model, separators=(",", ":")))
    print("saved", OUT, f"({OUT.stat().st_size // 1024} kB)", "with solution" if model["camera"] else "design only")


if __name__ == "__main__":
    main()
