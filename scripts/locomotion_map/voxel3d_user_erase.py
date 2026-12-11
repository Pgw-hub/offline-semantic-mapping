#!/usr/bin/env python3
"""사람이 Potree 뷰어에서 놓은 '지우기' 상자 안의 보행 맵 셀을 뺀다. numpy 만 씀 — 포털 프로세스에서도 돈다.

입력  compiled/locomotion/user_erase.json  (Potree 뷰어 ④ 패널 → 포털 저장)
      {"boxes": [{"id": 1, "c": [x, y, z], "s": [sx, sy, sz], "yaw": rad, "note": "..."}], "saved": "...", "tiles_sig": "..."}
      상자 = 중심 c, 크기 s (m), z 축 회전 yaw. 셀 중심 (ix+0.5, iy+0.5)*res_xy, (iz+0.5)*res_z 가 상자 안이면 뺀다 (출처 상관없이).
원본 compiled/locomotion/tiles 는 바꾸지 않는다. 로봇 패키지를 만들 때(robot_map_package.build) 패키지 안 voxel3d_tiles 에만 반영.
상자는 좌표라 보행 맵을 다시 만들어도 그대로 쓴다 (저장 뒤 타일이 바뀌었으면 로그로만 알림).
사용: voxel3d_user_erase.py <in_tiles> <out_tiles> <compiled 폴더>     (보통은 패키지 빌드가 부름)
      voxel3d_user_erase.py --count <tiles> <compiled 폴더>             (상자별 지울 셀 수만)
"""
import json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_voxel3d_from_pcd import REC, write_tiles
from voxel3d_user_fill import tiles_sig

MAX_BOXES = 200
SIZE_RANGE = (0.05, 30.0)


def path(comp):
    return os.path.join(comp, "locomotion", "user_erase.json")


def load(comp):
    f = path(comp)
    return json.load(open(f)) if os.path.exists(f) else {}


def check_boxes(boxes):
    """웹에서 온 상자 목록 검사·정리 → [{id, c, s, yaw, note}]. 잘못되면 ValueError."""
    if not isinstance(boxes, list): raise ValueError("boxes 는 목록")
    if len(boxes) > MAX_BOXES: raise ValueError(f"상자는 {MAX_BOXES} 개까지")
    out, seen = [], set()
    for k, b in enumerate(boxes):
        if not isinstance(b, dict): raise ValueError(f"상자 {k}: 형식")
        try:
            bid = int(b.get("id", k + 1)); c = [float(v) for v in b["c"]]; s = [float(v) for v in b["s"]]; yaw = float(b.get("yaw", 0.0))
        except (KeyError, TypeError, ValueError): raise ValueError(f"상자 {k}: c[3]·s[3]·yaw 숫자")
        if len(c) != 3 or len(s) != 3 or not all(math.isfinite(v) for v in c + s + [yaw]): raise ValueError(f"상자 {k}: c·s 는 숫자 3개")
        if not all(SIZE_RANGE[0] <= v <= SIZE_RANGE[1] for v in s): raise ValueError(f"상자 {k}: 크기는 {SIZE_RANGE[0]}–{SIZE_RANGE[1]} m")
        if bid in seen or bid < 1: raise ValueError(f"상자 번호 {bid} 겹침")
        seen.add(bid); note = str(b.get("note", ""))[:80]
        out.append({"id": bid, "c": [round(v, 4) for v in c], "s": [round(v, 4) for v in s], "yaw": round(math.remainder(yaw, 2 * math.pi), 5), "note": note})
    return out


def save(comp, boxes, tiles=None):
    out = check_boxes(boxes); f = path(comp); tmp = f + ".tmp"
    sig = tiles_sig(tiles) if tiles and os.path.exists(os.path.join(tiles, "index.json")) else None
    json.dump({"boxes": out, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "tiles_sig": sig}, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, f); return f


def inside(X, boxes):
    """X (N,3) 점 → (N,) 어느 상자 안이면 그 상자 번호, 아니면 0."""
    hit = np.zeros(len(X), np.int32)
    for b in boxes:
        (cx, cy, cz), (sx, sy, sz), yaw = b["c"], b["s"], b["yaw"]
        r = math.hypot(sx, sy) / 2; m = (np.abs(X[:, 0] - cx) <= r) & (np.abs(X[:, 1] - cy) <= r) & (np.abs(X[:, 2] - cz) <= sz / 2)
        if not m.any(): continue
        dx, dy = X[m, 0] - cx, X[m, 1] - cy; ca, sa = math.cos(yaw), math.sin(yaw)
        u, v = ca * dx + sa * dy, -sa * dx + ca * dy                                   # 상자 좌표로 돌림
        k = np.flatnonzero(m)[(np.abs(u) <= sx / 2) & (np.abs(v) <= sy / 2)]; hit[k[hit[k] == 0]] = b["id"]
    return hit


def read_tiles(tiles):
    idx = json.load(open(os.path.join(tiles, "index.json")))
    R = np.concatenate([np.fromfile(os.path.join(tiles, t["file"]), REC) for t in idx["tiles"]]) if idx["tiles"] else np.zeros(0, REC)
    X = np.c_[(R["ix"] + 0.5) * idx["res_xy"], (R["iy"] + 0.5) * idx["res_xy"], (R["iz"].astype(np.float64) + 0.5) * idx["res_z"]]
    return idx, R, X


def count(tiles, boxes):
    """상자별 지울 셀 수 {id: n} (출처별 합 포함)."""
    if not boxes: return {}, {}
    _, R, X = read_tiles(tiles); h = inside(X, boxes)
    per = {b["id"]: int((h == b["id"]).sum()) for b in boxes}
    src = {int(s): int(n) for s, n in zip(*np.unique(R["src"][h > 0], return_counts=True))}
    return per, src


def apply(in_tiles, out_tiles, comp, log=print):
    """지우기 상자가 있으면 out_tiles 에 새로 쓰고 정보 dict, 없으면 None (호출한 쪽이 그대로 복사)."""
    U = load(comp); boxes = U.get("boxes") or []
    if not boxes: return None
    try: boxes = check_boxes(boxes)
    except ValueError as e: log(f"주의: 사용자 지우기 넣지 않음 — user_erase.json 이상 ({e})"); return None
    if U.get("tiles_sig") and U["tiles_sig"] != tiles_sig(in_tiles):
        log("주의: 지우기 상자를 저장한 뒤 보행 맵이 바뀌었습니다 — 상자는 좌표라 그대로 적용합니다 (Potree 에서 한 번 확인 권장)")
    idx, R, X = read_tiles(in_tiles); h = inside(X, boxes); keep = h == 0; n = int((~keep).sum())
    per = {b["id"]: int((h == b["id"]).sum()) for b in boxes}
    src = {int(s): int(c) for s, c in zip(*np.unique(R["src"][~keep], return_counts=True))}
    R = R[keep]
    params = {k: v for k, v in idx.items() if k not in ("format", "record", "record_bytes", "byte_order", "index_to_world", "tile_of", "n_cells", "total_bytes", "tiles")}
    info = {"boxes": len(boxes), "cells": n, "per_box": per, "by_src": src, "tiles_sig": tiles_sig(in_tiles)}; params["user_erase"] = info
    write_tiles(out_tiles, np.c_[R["ix"], R["iy"], R["iz"]].astype(np.int64), R["count"].astype(np.int64), R["mean_z"], R["max_z"], R["cls"], R["src"],
                R["logodds"].astype(np.float32), params)
    empty = [b for b, c in per.items() if c == 0]
    log(f"사용자 지우기: 상자 {len(boxes)} 개 → 셀 {n:,} 개 뺌 (출처별 {src})" + (f" · 빈 상자 {empty}" if empty else ""))
    return info


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "--count":
        per, src = count(a[1], load(a[2]).get("boxes") or []); print(json.dumps({"per_box": per, "by_src": src}, ensure_ascii=False))
    elif len(a) == 3:
        if apply(a[0], a[1], a[2]) is None: print("지울 것 없음")
    else: sys.exit(__doc__)
