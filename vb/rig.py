"""The rig: which marker sits where (rig.json + frames file + CAD tracker pose) and the head
camera calibration. SPEC 3.3 and 4.1. All lengths in metres once loaded (CAD files are in mm)."""
import json
import re
import struct
import zlib
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np

from . import geom
from .stop import Stop

HANDS = ("right", "left")


class Stereo(NamedTuple):
    """Head camera. K 3x3, D for OpenCV (5 or 8 numbers), T_C1_C0 in metres, size = one eye
    (width, height) or None (calibration version 1), source = factory, own5 or own8."""
    K0: np.ndarray
    D0: np.ndarray
    K1: np.ndarray
    D1: np.ndarray
    T_C1_C0: np.ndarray
    size: Optional[Tuple[int, int]]
    serial: str
    source: str
    T_C0_IMU: Optional[np.ndarray]


def _read_json(path: Path, code: str) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise Stop(code, f"cannot read {path}: {err}. Check the path and the file.")


def _pose_mm(entry: dict) -> np.ndarray:
    """{"position": mm, "quaternion": x y z w} -> 4x4 in metres."""
    return geom.make(geom.R_from_quat(entry["quaternion"]), np.array(entry["position"]) / 1000.0)


class Rig:
    """Read with load_rig. `data` is the content of rig.json; `serials` maps the roles right,
    left, head, reference to a tracker serial or None; `layout_source` says per hand where
    T_Q_M comes from ("cad" or the layout file)."""

    def __init__(self, path: Path, data: dict, frames: dict, cad: dict):
        self.path = path
        self.data = data
        self.design = data["design"]
        self.dictionary = data["dictionary"]
        self.ignore_ids = list(data.get("ignore_ids", []))
        self.serials = {r: data.get(r, {}).get("tracker_serial")
                        for r in ("right", "left", "head", "reference")}
        self.layout_source = {h: "cad" for h in HANDS}
        base = frames["frames_in_base"]
        self.T_B_Q = _pose_mm(base["cube"])
        self._hand, self._face, self._side, self._measured, self._T_Q_M = {}, {}, {}, {}, {}
        for hand in HANDS:
            for key, m in data[hand]["markers"].items():
                i = int(key)
                self._hand[i], self._face[i] = hand, m["face"]
                self._side[i] = m["side_mm"] / 1000.0
                self._measured[i] = m["measured"]
                self._T_Q_M[i] = geom.inv(self.T_B_Q) @ _pose_mm(base[m["face"]])
        self._T_B_G = {h: _pose_mm(cad[h + "_gripper"]["tracker_in_base"]) for h in HANDS}
        self._T_Q_G = {h: _pose_mm(cad[h + "_gripper"]["tracker_in_cube"]) for h in HANDS}

    def ids(self, hand: Optional[str] = None) -> list:
        """Marker IDs of one hand, or of both, sorted."""
        return sorted(i for i, h in self._hand.items() if hand in (None, h))

    def hand_of(self, marker_id: int) -> Optional[str]:
        return self._hand.get(int(marker_id))

    def face(self, marker_id: int) -> str:
        return self._face[int(marker_id)]

    def T_Q_M(self, hand: str, marker_id: int) -> np.ndarray:
        """Pose of the marker (origin at its centre, z out of the sticker) in the cube frame."""
        if self._hand.get(int(marker_id)) != hand:
            raise Stop("rig_field", f"marker {marker_id} is not on the {hand} gripper in {self.path.name}.")
        return self._T_Q_M[int(marker_id)].copy()

    def T_B_G_cad(self, hand: str) -> np.ndarray:
        """Tracker in base_link, from CAD."""
        return self._T_B_G[hand].copy()

    def T_G_Q_cad(self, hand: str) -> np.ndarray:
        """Cube in the tracker frame, from CAD."""
        return geom.inv(self._T_Q_G[hand])

    def side_m(self, marker_id: int) -> float:
        return self._side[int(marker_id)]

    def size_measured(self, hand: str):
        """False if any marker of the hand is not measured, else "bars" if any is from the
        printed bars, else "caliper"."""
        kinds = [self._measured[i] for i in self.ids(hand)]
        if not all(kinds):
            return False
        return "bars" if "bars" in kinds else "caliper"

    def use_layout(self, path) -> None:
        """Take T_Q_M of one hand from calib/cube_<hand>.json (see vb/API.md for the format).
        Markers that are not in the file keep their CAD place."""
        path = Path(path)
        data = _read_json(path, "rig_field")
        hand = data.get("hand")
        if hand not in HANDS or not isinstance(data.get("markers"), dict):
            raise Stop("rig_field", f"{path}: needs the fields hand (right or left) and markers. "
                                    "Write it again with cube_layout.py.")
        new = {}
        for key, m in data["markers"].items():
            T = np.asarray(m.get("T_Q_M", []), float)
            if self._hand.get(int(key)) != hand or T.shape != (4, 4) or not np.isfinite(T).all():
                raise Stop("rig_field", f"{path}: markers.{key} is not a 4x4 T_Q_M of a {hand} marker.")
            new[int(key)] = T
        self._T_Q_M.update(new)
        self.layout_source[hand] = str(path)


def _check_rig(data: dict, frames: dict, path: Path) -> None:
    def bad(field: str, why: str):
        raise Stop("rig_field", f"{path.name}: {field} {why}. Correct this field.")

    seen = {}
    for hand in HANDS:
        faces = []
        for key, m in data[hand]["markers"].items():
            field = f"{hand}.markers.{key}"
            i = int(key)
            if i in seen:
                bad(field, f"uses an ID that {seen[i]} already has")
            seen[i] = field
            if not 0 <= i <= 49 or i == 28:
                bad(field, "has an ID that is not allowed (0 to 49, never 28)")
            face = m.get("face")
            if face not in frames["frames_in_base"]:
                bad(field + ".face", f"is not a frame of the frames file: {face}")
            if face in faces:
                bad(field + ".face", "is used twice on this gripper")
            faces.append(face)
            if not isinstance(m.get("side_mm"), (int, float)) or m["side_mm"] <= 0:
                bad(field + ".side_mm", "must be the black side in mm")
            if m.get("measured") not in (False, "caliper", "bars"):
                bad(field + ".measured", 'must be "caliper", "bars" or false')
        wanted = frames["marker_ids"][hand + "_gripper"]
        got = {m["face"]: int(k) for k, m in data[hand]["markers"].items()}
        if got != wanted:
            bad(f"{hand}.markers", f"differ from the frames file, which has {wanted}")
    serials = {}
    for role in ("right", "left", "head", "reference"):
        s = data.get(role, {}).get("tracker_serial")
        if s is not None:
            if s in serials:
                bad(f"{role}.tracker_serial", f"is the same as {serials[s]}.tracker_serial")
            serials[s] = role


def load_rig(path) -> Rig:
    """rig.json plus the two files it names (paths relative to its folder). Stop rig_field."""
    path = Path(path)
    data = _read_json(path, "rig_field")
    try:
        frames = _read_json(path.parent / data["frames_file"], "rig_field")
        cad = _read_json(path.parent / data["vive_cad_file"], "rig_field")[data["design"]]
        _check_rig(data, frames, path)
        return Rig(path, data, frames, cad)
    except KeyError as err:
        raise Stop("rig_field", f"{path.name} or a file it names has no field {err}. Add it.")


def _numbers(text: str, key: str) -> list:
    return [[float(x) for x in m.split(",")] for m in re.findall(key + r": \[(.*?)\]", text)]


def _matrix(text: str) -> np.ndarray:
    """The first four "- [a, b, c, d]" rows of the text."""
    rows = re.findall(r"- \[(.*?)\]", text)[:4]
    return np.array([[float(x) for x in r.split(",")] for r in rows]).reshape(4, 4)


def _cam_matrix(i: list) -> np.ndarray:
    return np.array([[i[0], 0, i[2]], [0, i[1], i[3]], [0, 0, 1.0]])


def _parse_yaml(text: str, serial: str) -> Stereo:
    """The few fields we need; PyYAML is not installed."""
    cam0 = text[text.index("cam0:"):text.index("cam1:")]
    cam1 = text[text.index("cam1:"):]
    cams = []
    for block in (cam0, cam1):
        cams.append((_cam_matrix(_numbers(block, "intrinsics")[0]),
                     np.array(_numbers(block, "distortion_coeffs")[0]),
                     tuple(int(v) for v in _numbers(block, "resolution")[0])))
    if cams[0][2] != cams[1][2]:
        raise ValueError("the two eyes have different picture sizes")
    T_C0_IMU = _matrix(cam0.split("T_cam_imu:")[1]) if "T_cam_imu:" in cam0 else None
    return Stereo(cams[0][0], cams[0][1], cams[1][0], cams[1][1],
                  _matrix(cam1.split("T_cn_cnm1:")[1]), cams[0][2], serial, "factory", T_C0_IMU)


def _load_bin(b: bytes, path: Path) -> Stereo:
    if len(b) < 68 or b[:4] != b"ZXCZ":
        raise Stop("version", f"{path} is not a stereo calibration file (no ZXCZ header). "
                              "Give the decrypted stereo_calibration.bin.")
    version, n = struct.unpack("<II", b[4:12])
    if len(b) != 64 + n + 4 or zlib.crc32(b[:-4]) != struct.unpack("<I", b[-4:])[0]:
        raise Stop("crc", f"{path} is damaged (length or CRC32 wrong). Decrypt or copy it again.")
    serial = b[12:64].split(b"\0")[0].decode("ascii", "replace")
    if version == 1 and n == 896:
        d = np.frombuffer(b[64:-4], "<f8")
        T = geom.make(d[34:43].reshape(3, 3), d[43:46] / 1000.0)
        return Stereo(d[0:9].reshape(3, 3).copy(), d[9:17].copy(), d[17:26].reshape(3, 3).copy(),
                      d[26:34].copy(), T, None, serial, "factory", None)
    if version == 2:
        try:
            return _parse_yaml(b[64:-4].decode("utf-8"), serial)
        except (ValueError, IndexError) as err:
            raise Stop("version", f"{path}: version 2 but the text is not as expected ({err}). "
                                  "Show this file to whoever maintains vb/rig.py.")
    raise Stop("version", f"{path}: calibration version {version} is not known. Use version 1 or 2.")


def _load_own(path: Path) -> Stereo:
    d = _read_json(path, "version")
    try:
        imu = d.get("T_C0_IMU")
        st = Stereo(np.array(d["K0"], float).reshape(3, 3), np.array(d["D0"], float).ravel(),
                    np.array(d["K1"], float).reshape(3, 3), np.array(d["D1"], float).ravel(),
                    np.array(d["T_C1_C0"], float).reshape(4, 4),
                    (int(d["size"][0]), int(d["size"][1])), str(d["serial"]), str(d["source"]),
                    None if imu is None else np.array(imu, float).reshape(4, 4))
    except (KeyError, TypeError, ValueError, IndexError) as err:
        raise Stop("version", f"{path}: not a head camera file of calib_camera.py ({err}). Write it again.")
    return st


def load_stereo(path) -> Stereo:
    """stereo_calibration.bin version 1 or 2, or our own head_camera_<serial>.json."""
    path = Path(path)
    if path.suffix == ".json":
        return _load_own(path)
    if path.suffix == ".srx":
        raise Stop("encrypted", f"{path} is encrypted. Decrypt the session with the kit first.")
    try:
        data = path.read_bytes()
    except OSError as err:
        raise Stop("version", f"cannot read {path}: {err}. Check the path.")
    return _load_bin(data, path)


# ------------------------------------------------------------------ python -m vb.rig rig.json
def still_open(rig: Rig) -> list:
    """What a person still has to fill in or correct before the stand test."""
    out = [f"{role}.tracker_serial is empty" for role in ("right", "left", "reference") if not rig.serials.get(role)]
    if not rig.data.get("head", {}).get("camera_serial"):
        out.append("head.camera_serial is empty")
    out += [f"{hand} gripper: a marker size is not measured (measured: false)"
            for hand in HANDS if not rig.size_measured(hand)]
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m vb.rig", description="Shows what is in rig.json and what is still open.")
    ap.add_argument("rig", nargs="?", default="rig.json")
    rig = load_rig(ap.parse_args(argv).rig)
    for role in ("right", "left", "reference", "head"):
        print(f"{role:<10} tracker {rig.serials.get(role) or '-'}")
    print(f"{'head':<10} camera  {rig.data.get('head', {}).get('camera_serial') or '-'}")
    for hand in HANDS:
        sizes = ", ".join(f"{i}: {1000 * rig.side_m(i):.2f}" for i in rig.ids(hand))
        print(f"{hand:<10} markers, mm  {sizes}  ({rig.size_measured(hand) or 'not measured'})")
    problems = still_open(rig)
    for line in problems:
        print(f"OPEN: {line}")
    print("rig.json is not complete yet" if problems else "rig.json is complete")
    return 1 if problems else 0


if __name__ == "__main__":
    import sys
    from .stop import run_main
    sys.exit(run_main(main))
