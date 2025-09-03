import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import torch


def _read_points_from_scene_txt(scene_txt_path: str, max_points: int = 8000) -> torch.Tensor:
    """
    Read Robot@Home2 reconstructed scene point cloud from a *_scene.txt file.
    File format:
      header comments
      [number_of_points]
      x y z r g b (floats in [0,1] for rgb per observed samples)
    Returns: Tensor [N, 3] xyz. (RGB ignored in plan A)
    """
    assert os.path.exists(scene_txt_path), f"Scene file not found: {scene_txt_path}"
    with open(scene_txt_path, "r") as f:
        lines = f.readlines()
    # Skip comment lines starting with '#'
    ptr = 0
    while ptr < len(lines) and lines[ptr].lstrip().startswith("#"):
        ptr += 1
    if ptr >= len(lines):
        raise ValueError(f"Malformed scene file (no point count): {scene_txt_path}")
    try:
        npts = int(lines[ptr].strip())
    except Exception:
        # Some files may not have explicit count; treat rest as points
        npts = len(lines) - ptr
        ptr -= 1  # so that next line is first point
    ptr += 1
    coords: List[List[float]] = []
    for i in range(ptr, len(lines)):
        parts = lines[i].strip().split()
        if len(parts) < 3:
            continue
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        except Exception:
            continue
        coords.append([x, y, z])
        if len(coords) >= max_points:
            break
    if not coords:
        raise ValueError(f"No points parsed from {scene_txt_path}")
    return torch.tensor(coords, dtype=torch.float32)


def _find_scene_txt(root_scene_dir: str, home: str, room: str) -> Optional[str]:
    """Best-effort path resolver to a reconstructed scene txt under rh2_files/scene.
    Tries canonical pattern session_1/<home>/<room>/subsession_1/*_scene.txt
    Falls back to scanning glob patterns.
    """
    base = os.path.join(root_scene_dir, "session_1", home, room, "subsession_1")
    if os.path.isdir(base):
        # pick the first *_scene.txt
        for fn in os.listdir(base):
            if fn.endswith("_scene.txt"):
                return os.path.join(base, fn)
        # Also accept files like '2_scene.txt'
        if os.path.exists(os.path.join(base, "2_scene.txt")):
            return os.path.join(base, "2_scene.txt")
    # fallback scan few levels
    for sess in os.listdir(root_scene_dir):
        sess_dir = os.path.join(root_scene_dir, sess)
        if not os.path.isdir(sess_dir):
            continue
        home_dir = os.path.join(sess_dir, home)
        if not os.path.isdir(home_dir):
            continue
        # room may be like kitchen1; ensure directory exists
        for sub in os.listdir(home_dir):
            if not sub.startswith(room.split("_")[0]):
                continue
            cand = os.path.join(home_dir, sub)
            # find any subsession
            for ss in os.listdir(cand):
                subdir = os.path.join(cand, ss)
                if not os.path.isdir(subdir):
                    continue
                for fn in os.listdir(subdir):
                    if fn.endswith("_scene.txt") or fn == "2_scene.txt":
                        return os.path.join(subdir, fn)
    return None


class RobotAtHome2Dataset:
    """
    Minimal RH2 dataset adapter for plan A.
    Returns one sample per object instance in a room, with:
      - featurized_sensor_pointcloud: {'points': Tensor [N,3]}
      - lang_data: {'text_caption': str, 'gt_boxes': Tensor [1,3,2]}
    """

    def __init__(
        self,
        rh2_db_path: str,
        rh2_files_root: str,
        split: str = "train",
        homes: Optional[List[str]] = None,
        rooms_per_home: Optional[int] = None,
        max_points_per_scene: int = 8000,
        return_featurized_pointcloud: bool = False,
        cache_path: str = "cache",
    ) -> None:
        assert os.path.exists(rh2_db_path), f"RH2 db not found: {rh2_db_path}"
        self.db_path = rh2_db_path
        self.files_root = rh2_files_root
        self.scene_root = os.path.join(rh2_files_root, "scene")
        self.max_points = max_points_per_scene
        self.split = split
        self.return_featurized_pointcloud = return_featurized_pointcloud
        self.cache_path = cache_path

        self.conn = sqlite3.connect(self.db_path)
        self._build_index(homes=homes, rooms_per_home=rooms_per_home)

    def _build_index(self, homes: Optional[List[str]], rooms_per_home: Optional[int]):
        cur = self.conn.cursor()
        # homes lookup
        cur.execute("SELECT id, name FROM rh_homes")
        homes_all = cur.fetchall()
        name2home = {n: i for (i, n) in homes_all}
        if homes:
            home_ids = [name2home[h] for h in homes if h in name2home]
        else:
            home_ids = [i for (i, _) in homes_all]
        # rooms
        scenes: List[Tuple[int, str, str]] = []  # (room_id, home_name, room_name)
        for hid in home_ids:
            cur.execute("SELECT id, name FROM rh_rooms WHERE home_id=?", (hid,))
            rows = cur.fetchall()
            if rooms_per_home is not None:
                rows = rows[: rooms_per_home]
            for rid, rname in rows:
                # rname like 'alma_kitchen1' -> home and room
                if "_" in rname:
                    home_name, room_name = rname.split("_", 1)
                else:
                    # fallback: find home by id
                    cur.execute("SELECT name FROM rh_homes WHERE id=?", (hid,))
                    home_name = cur.fetchone()[0]
                    room_name = rname
                scenes.append((rid, home_name, room_name))
        # Build samples by joining scene boxes table
        samples: List[Dict[str, Any]] = []
        for rid, home_name, room_name in scenes:
            # pick scene file path
            scene_file = _find_scene_txt(self.scene_root, home_name, room_name)
            if not scene_file:
                continue
            # extract objects
            cur.execute(
                "SELECT object_name, bb_corner1_x, bb_corner1_y, bb_corner1_z, bb_corner2_x, bb_corner2_y, bb_corner2_z "
                "FROM rh2_scene_bb_objects WHERE room_id=?",
                (rid,),
            )
            objs = cur.fetchall()
            if not objs:
                continue
            for obj in objs:
                obj_name = obj[0]  # like 'faucet_0'
                c1 = obj[1:4]
                c2 = obj[4:7]
                samples.append(
                    {
                        "home": home_name,
                        "room": room_name,
                        "room_id": rid,
                        "scene_file": scene_file,
                        "object_name": obj_name,
                        "bb_c1": c1,
                        "bb_c2": c2,
                    }
                )
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        # Load points for this room's scene
        pts = _read_points_from_scene_txt(s["scene_file"], max_points=self.max_points)
        # Form GT box for this object (axis-aligned box)
        c1 = torch.tensor(s["bb_c1"], dtype=torch.float32)
        c2 = torch.tensor(s["bb_c2"], dtype=torch.float32)
        bb = torch.stack([torch.minimum(c1, c2), torch.maximum(c1, c2)], dim=-1)  # [3,2]
        gt_boxes = bb.unsqueeze(0)  # [1,3,2]
        # Caption: 'the <class>' from object_name prefix before '_'
        cls = s["object_name"].split("_")[0]
        caption = f"the {cls}"

        scene_name = f"{s['home']}_{s['room']}"
        if self.return_featurized_pointcloud:
            cache_dir = os.path.join(self.cache_path, "RH2")
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = os.path.join(cache_dir, f"{scene_name}.pt")
            if os.path.exists(cache_file):
                data = torch.load(cache_file)
                fspc = {
                    "points": data.get("points", pts),
                    "rgb": data.get("rgb", None),
                    "features_clip": data.get("features_clip", None),
                    "features_dino": data.get("features_dino", None),
                }
            else:
                fspc = {"points": pts}
        else:
            fspc = {"points": pts}

        return {
            "scene_name": scene_name,
            "featurized_sensor_pointcloud": fspc,
            "lang_data": {"text_caption": caption, "gt_boxes": gt_boxes},
        }
