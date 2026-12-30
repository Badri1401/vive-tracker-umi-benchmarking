"""The V11 URDF with the Vive bracket and tracker, and a URDF of the head camera (SPEC 5.10).

Writes <out>/umi_v11_right_vive.urdf, <out>/umi_v11_left_vive.urdf, <out>/meshes/ and, only if there
is a head.json, <out>/umi_head.urdf. Example:
  python make_urdf.py --calib calib/stand.json --out out
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

import calib_offsets as co
from vb import geom, limits
from vb.rig import HANDS, load_rig, load_stereo
from vb.stop import Stop, run_main

PROJECT = Path(__file__).resolve().parent
SADDLE = '<mesh filename="meshes/Hand_Saddle_V11_{}Hand.stl"{}/>'
MM = ' scale="0.001 0.001 0.001"'


def origin(T: np.ndarray) -> str:
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
    return ('<origin xyz="' + " ".join(f"{v:.9f}" for v in T[:3, 3]) + '" rpy="'
            + " ".join(f"{v:.9f}" for v in rpy) + '"/>')


def joint(name: str, parent: str, child: str, T: np.ndarray, note: str = "") -> str:
    comment = f"  <!-- {note} -->\n" if note else ""
    return (f'{comment}  <joint name="{name}" type="fixed"><parent link="{parent}"/>'
            f'<child link="{child}"/>{origin(T)}</joint>\n')


def mesh_link(name: str, mesh: str) -> str:
    g = f'<geometry><mesh filename="meshes/{mesh}"{MM}/></geometry>'
    return f'  <link name="{name}">\n    <visual>{g}</visual>\n    <collision>{g}</collision>\n  </link>\n'


def tracker_link(name: str, note: str) -> str:
    i = 0.4 * limits.TRACKER_KG * limits.TRACKER_BALL_M ** 2
    return (f'  <!-- {note} -->\n  <link name="{name}">\n    <inertial><mass value="{limits.TRACKER_KG}"/>'
            f'<inertia ixx="{i:.3g}" ixy="0" ixz="0" iyy="{i:.3g}" iyz="0" izz="{i:.3g}"/></inertial>\n  </link>\n')


def keep_folders(text: str, robot: str) -> str:
    """MuJoCo drops the folder of a mesh name unless it is told not to; other readers skip this line."""
    tag = f'<robot name="{robot}">'
    if tag not in text:
        raise RuntimeError(f"the URDF has no {tag}")
    return text.replace(tag, tag + '\n  <mujoco><compiler strippath="false"/></mujoco>')


def gripper_urdf(base: str, hand: str, T_B_G: np.ndarray, measured: bool, failed: bool = False) -> str:
    text = base
    if hand == "left":
        old = SADDLE.format("Right", "")
        if old not in text:
            raise RuntimeError("the V11 URDF does not name the right hand saddle as expected")
        text = text.replace(old, SADDLE.format("Left", MM))
        text = text.replace('<robot name="umi_v11_handheld">',
                            '<!-- left hand: left saddle and left bracket; the base_link inertia is the one of '
                            'the right hand -->\n<robot name="umi_v11_handheld">')
    text = keep_folders(text, "umi_v11_handheld")
    how = "measured: T_B_Q * inv(T_G_Q)" if measured else "CAD, not measured"
    if measured and failed:
        how += ". WARNING: the test poses of this calibration FAILED"
    add = (mesh_link("vive_mount", f"Vive_Mount_{hand.upper()}_in_place.stl")
           + joint("vive_mount_joint", "base_link", "vive_mount", np.eye(4))
           + tracker_link("vive_tracker", "frame: origin at the 1/4 inch screw on the mounting face; its centre of "
                                          "mass is not there, and its inertia is a rough value, not measured")
           + joint("vive_tracker_joint", "base_link", "vive_tracker", T_B_G, how))
    head, end, tail = text.rpartition("</robot>")
    return head + add + end + tail


def head_urdf(T_H_C: np.ndarray, stereo) -> str:
    out = ('<?xml version="1.0"?>\n<!-- Head camera on its Vive tracker. Camera frames: x right, y down, z forward. '
           'head_camera_left = cam0. -->\n<robot name="umi_head">\n')
    out += tracker_link("head_tracker", "frame: origin at the 1/4 inch screw; inertia rough, not measured")
    frames = [("head_camera_left", T_H_C, "measured by calib_offsets.py"),
              ("head_camera_right", T_H_C @ geom.inv(stereo.T_C1_C0), "from the stereo calibration")]
    if stereo.T_C0_IMU is not None:
        frames.append(("head_imu", T_H_C @ stereo.T_C0_IMU,
                       "from T_cam_imu: the lever arm is a board constant, uncertain by 12 to 20 mm"))
    for name, T, note in frames:
        out += f'  <link name="{name}"/>\n' + joint(name + "_joint", "head_tracker", name, T, note)
    return out + "</robot>\n"


def read_back(path: Path, wanted: dict) -> None:
    """Multiply the joints of the written file and compare with the poses that were meant."""
    robot = ET.parse(path).getroot()
    links = {link.get("name") for link in robot.findall("link")}
    up = {}
    for j in robot.findall("joint"):
        o = j.find("origin")
        xyz = np.array(o.get("xyz", "0 0 0").split(), float)
        rpy = np.array(o.get("rpy", "0 0 0").split(), float)
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        if parent not in links or child not in links:
            raise RuntimeError(f"{path.name}: joint {j.get('name')} names a link that does not exist")
        up[child] = (parent, geom.make(Rotation.from_euler("xyz", rpy).as_matrix(), xyz))
    for name, T in wanted.items():
        got, link = np.eye(4), name
        while link in up:
            link, step = up[link]
            got = step @ got
        d, a = geom.pose_error(got, T)
        if name not in up or d > limits.URDF_READ_BACK_M or np.degrees(a) > limits.URDF_READ_BACK_DEG:
            raise RuntimeError(f"{path.name}: {name} is {1000 * d:.3f} mm and {np.degrees(a):.4f} deg off")


def load_in_mujoco(path: Path) -> None:
    import mujoco
    mujoco.MjModel.from_xml_path(str(path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", help="calib/stand.json or head.json; without it all poses are from CAD")
    ap.add_argument("--head", help="head.json (default: next to --calib, if it is there)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rig", default=str(PROJECT / "rig.json"))
    ap.add_argument("--force", action="store_true", help="overwrite the URDF files")

    def run():
        a = ap.parse_args(argv)
        out = Path(a.out)
        stand, head, head_path = None, None, Path(a.head) if a.head else None
        if a.calib:
            data = co.read_json(a.calib, "mixed_inputs")
            if data.get("stage") == "head":
                head_path = Path(a.calib)
                named = Path(data["stand_json"]["path"])
                stand = co.read_json(named if named.is_file() else head_path.parent / "stand.json", "mixed_inputs")
            else:
                stand = data
                near = Path(a.calib).parent / "head.json"
                if head_path is None and near.is_file():
                    head_path = near
        if head_path:
            head = co.read_json(head_path, "mixed_inputs")
        if head and stand:
            used = head_path.parent / "stand.json"
            if a.calib and Path(a.calib).name != head_path.name:
                used = Path(a.calib)
            named = Path((head.get("stand_json") or {}).get("path", ""))
            if named.is_file() and not used.is_file():
                used = named
            if not used.is_file() or co.sha256(used) != (head.get("stand_json") or {}).get("sha256"):
                raise Stop("mixed_inputs", f"{head_path} was made with another stand.json. Run the head "
                                           "calibration again.")
        names = [f"umi_v11_{h}_vive.urdf" for h in HANDS] + (["umi_head.urdf"] if head else [])
        if not a.force:
            for name in names:
                if (out / name).exists():
                    raise Stop("exists", f"{out / name} exists already. Give another --out, or add --force.")

        rig = load_rig(a.rig)
        design = PROJECT / "design"
        base = (design / "umi_v11_handheld.urdf").read_text()
        files = {}
        for hand in HANDS:
            measured = bool(stand) and hand in stand.get("T_G_Q", {})
            T_B_G = (rig.T_B_Q @ geom.inv(np.array(stand["T_G_Q"][hand], float)) if measured
                     else rig.T_B_G_cad(hand))
            failed = bool(stand) and (stand.get("test") or {}).get("passed") is False
            if measured and failed:
                print(f"RED: {hand}: the test poses of this calibration FAILED", file=sys.stderr)
            files[f"umi_v11_{hand}_vive.urdf"] = (gripper_urdf(base, hand, T_B_G, measured, failed),
                                                  {"vive_tracker": T_B_G, "vive_mount": np.eye(4)})
            if not measured:
                print(f"{hand}: no measured tracker pose, using CAD")
        if head:
            where = head["inputs"]["stereo"].get("path")
            if not where:
                raise Stop("mixed_inputs", f"{head_path} does not say which camera file it used. Make it again.")
            stereo = load_stereo(where)
            T_H_C = np.array(head["T_H_C"], float)
            wanted = {"head_camera_left": T_H_C, "head_camera_right": T_H_C @ geom.inv(stereo.T_C1_C0)}
            if stereo.T_C0_IMU is not None:
                wanted["head_imu"] = T_H_C @ stereo.T_C0_IMU
            files["umi_head.urdf"] = (head_urdf(T_H_C, stereo), wanted)
        else:
            print("no head.json: umi_head.urdf is not written")

        meshes = sorted((design / "meshes").glob("*.stl"))
        meshes += [design / "bracket" / f"Vive_Mount_{h.upper()}_in_place.stl" for h in HANDS]
        left = design / "meshes" / "Hand_Saddle_V11_LeftHand.stl"   # in mm, the right one is in metres
        if left not in meshes:
            meshes.append(left)      # so that a missing one is named below
        (out / "meshes").mkdir(parents=True, exist_ok=True)
        for mesh in tqdm(meshes, desc="copying meshes", unit="file"):
            if not mesh.is_file():
                raise Stop("mixed_inputs", f"the mesh {mesh} is missing. Copy it there and run again.")
            shutil.copyfile(mesh, out / "meshes" / mesh.name)
        for name, (text, wanted) in files.items():
            co.write_text(out / name, text)
            read_back(out / name, wanted)
            load_in_mujoco(out / name)
            print(f"written and checked: {out / name}")
        return 0

    return run_main(run)


if __name__ == "__main__":
    sys.exit(main())
