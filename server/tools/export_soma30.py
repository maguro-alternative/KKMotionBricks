"""Export the SOMA 30-joint skeleton (names, parents, T-pose positions in metres) to JSON.

Run with the MotionBricks Python, from the MotionBricks checkout:

    C:\\motiongen\\motionbricks\\.venv\\Scripts\\python.exe export_soma30.py <KKMotionBricks>\\data\\somaskel30.json

The 30 joints are the subset Kimodo and MotionBricks exchange poses in (see mb_gen.py). Kimodo ships its
own copy of this skeleton; here it is derived from MotionBricks' 77-joint USD so MotionBricks can be used
without installing Kimodo. Joint positions differ from Kimodo's by under 4 cm (measured by MMD-AINakawari).
"""
import json
import sys

from scipy.spatial.transform import Rotation as R

from motionbricks.io.usd import load_skeleton_from_usd
from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file

# Order matters: parents come before children, and poses are flat arrays in this order.
NAMES = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase",
]


def main():
    skeleton = load_skeleton_from_usd(get_asset_file("human", "soma_base_skel_minimal_no_root.usd"), SOMA_SKELETON_PRIM_PATH)
    mb_names = list(skeleton.joint_names)
    mb_parents = [int(p) for p in skeleton.parent_indices.numpy()]
    ref = skeleton.reference_local_transforms.numpy()  # [77, 7] position + quaternion x,y,z,w

    missing = [n for n in NAMES if n not in mb_names]
    if missing:
        print("joints in the USD:", mb_names)
        raise SystemExit(f"not in the MotionBricks skeleton: {missing}")

    # world rest transforms of all 77 joints
    rot, pos = [None] * len(mb_names), [None] * len(mb_names)
    for j, p in enumerate(mb_parents):
        r = R.from_quat(ref[j, 3:7])
        if p < 0:
            rot[j], pos[j] = r, ref[j, :3].astype(float)
        else:
            rot[j], pos[j] = rot[p] * r, pos[p] + rot[p].apply(ref[j, :3])

    index = {n: i for i, n in enumerate(NAMES)}
    parents = []
    for n in NAMES:
        p = mb_parents[mb_names.index(n)]
        while p >= 0 and mb_names[p] not in index:  # nearest ancestor that is one of the 30
            p = mb_parents[p]
        parents.append(index[mb_names[p]] if p >= 0 else -1)
    if any(p >= i for i, p in enumerate(parents)):
        raise SystemExit("NAMES is not ordered parents-first")

    neutral = [[float(v) for v in pos[mb_names.index(n)]] for n in NAMES]
    out = {"name": "somaskel30", "source": "motionbricks soma_base_skel_minimal_no_root.usd",
           "names": NAMES, "parents": parents, "neutral_joints": neutral,
           "neutral_flat": [v for p in neutral for v in p], "root_idx": 0}
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for n, p, q in zip(NAMES, parents, neutral):
        print(f"{n:22s} parent={NAMES[p] if p >= 0 else '-':16s} pos={[round(v, 3) for v in q]}")


if __name__ == "__main__":
    main()
