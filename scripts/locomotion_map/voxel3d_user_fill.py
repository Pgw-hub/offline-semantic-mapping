#!/usr/bin/env python3
"""사람이 고른 '메우기' 후보를 보행 맵 타일에 넣는다 (src 6 = user fill). numpy 만 씀 — 포털 프로세스에서도 돈다.

입력  compiled/locomotion/fill_candidates.{json,npz}  (voxel3d_fill_candidates.py — 후보별 메울 열 ix iy z)
      compiled/locomotion/user_fill.json              (Potree 뷰어 → 포털 저장: {"tiles_sig", "cand_sig", "decisions": {"<id>": "fill"|"skip"}, "saved"})
원본 compiled/locomotion/tiles 는 바꾸지 않는다. 로봇 패키지를 만들 때(robot_map_package.build) 패키지 안 voxel3d_tiles 에만 넣는다.
후보를 만든 뒤 타일이 바뀌었으면(tiles_sig 다름) 넣지 않고 알린다 — 후보를 다시 찾고 다시 고를 것.
사용: voxel3d_user_fill.py <in_tiles> <out_tiles> <compiled 폴더>     (보통은 패키지 빌드가 부름)
"""
import hashlib, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_voxel3d_from_pcd import REC, write_tiles

USER_FILL_SRC = 6


def tiles_sig(tiles):
    return hashlib.sha1(open(os.path.join(tiles, "index.json"), "rb").read()).hexdigest()[:16]


def cand_sig(comp):
    """후보 집합 서명 — 후보를 다시 찾아 번호·열이 바뀌면 달라짐 (같은 내용으로 다시 찾으면 같음). 결정은 번호로 저장하니 이것으로 짝을 맞춘다."""
    f = os.path.join(comp, "locomotion", "fill_candidates.npz")
    if not os.path.exists(f): return None
    F = np.load(f); h = hashlib.sha1()
    for k in ("id", "ix", "iy", "z"): h.update(np.ascontiguousarray(F[k]).tobytes())
    return h.hexdigest()[:16]


def load(comp):
    """(후보 json, 결정 dict) — 없으면 (None, {})."""
    loco = os.path.join(comp, "locomotion"); cj = os.path.join(loco, "fill_candidates.json"); uj = os.path.join(loco, "user_fill.json")
    S = json.load(open(cj)) if os.path.exists(cj) else None
    U = json.load(open(uj)) if os.path.exists(uj) else {}
    return S, U


def plan(tiles, comp):
    """넣을 열 (ix, iy, z) 와 설명. 넣을 것이 없거나 맞지 않으면 (None, 이유)."""
    S, U = load(comp); dec = (U or {}).get("decisions") or {}
    fill = sorted(int(k) for k, v in dec.items() if v == "fill")
    if not fill: return None, "사용자 메우기 없음"
    if S is None or not os.path.exists(os.path.join(comp, "locomotion", "fill_candidates.npz")): return None, "후보 파일 없음"
    sig = tiles_sig(tiles)
    if S.get("tiles_sig") != sig or U.get("tiles_sig") != sig:
        return None, f"보행 맵이 후보를 찾은 뒤 바뀜 (후보 {S.get('tiles_sig')}, 결정 {U.get('tiles_sig')}, 지금 {sig}) — 후보를 다시 찾고 다시 고르세요"
    if U.get("cand_sig") != cand_sig(comp):
        return None, "결정을 저장한 뒤 후보를 다시 찾음 (번호가 달라졌을 수 있음) — Potree ③ 패널에서 다시 고르고 저장하세요"
    F = np.load(os.path.join(comp, "locomotion", "fill_candidates.npz")); m = np.isin(F["id"], fill)
    return (F["ix"][m].astype(np.int64), F["iy"][m].astype(np.int64), F["z"][m].astype(np.float64), fill), None


def apply(in_tiles, out_tiles, comp, log=print):
    """메우기가 있으면 out_tiles 에 새로 쓰고 정보 dict 를 돌려줌, 없으면 None (호출한 쪽이 그대로 복사)."""
    p, why = plan(in_tiles, comp)
    if p is None:
        if why != "사용자 메우기 없음": log(f"주의: 사용자 메우기 넣지 않음 — {why}")
        return None
    fx, fy, fz, ids = p
    idx = json.load(open(os.path.join(in_tiles, "index.json"))); rz = idx["res_z"]
    R = np.concatenate([np.fromfile(os.path.join(in_tiles, t["file"]), REC) for t in idx["tiles"]])
    I_old = np.c_[R["ix"], R["iy"], R["iz"]].astype(np.int64); I_new = np.c_[fx, fy, np.floor(fz / rz)].astype(np.int64)
    C = 2000003; ko = (I_old[:, 0] * C + I_old[:, 1]) * 4096 + I_old[:, 2]; kn = (I_new[:, 0] * C + I_new[:, 1]) * 4096 + I_new[:, 2]
    new = ~np.isin(kn, ko); I_new, fz = I_new[new], fz[new]; n = len(I_new)
    params = {k: v for k, v in idx.items() if k not in ("format", "record", "record_bytes", "byte_order", "index_to_world", "tile_of", "n_cells", "total_bytes", "tiles")}
    params["source_codes"] = {**idx.get("source_codes", {}), str(USER_FILL_SRC): "user fill (Potree 뷰어에서 고른 후보, voxel3d_user_fill.py)"}
    info = {"candidates": ids, "cells": int(n), "tiles_sig": tiles_sig(in_tiles)}; params["user_fill"] = info
    write_tiles(out_tiles, np.concatenate([I_old, I_new]), np.r_[R["count"].astype(np.int64), np.zeros(n, np.int64)],
                np.r_[R["mean_z"], fz].astype(np.float32), np.r_[R["max_z"], fz].astype(np.float32), np.r_[R["cls"], np.full(n, 255, np.uint8)],
                np.r_[R["src"], np.full(n, USER_FILL_SRC, np.uint8)], np.r_[R["logodds"].astype(np.float32), np.zeros(n, np.float32)], params)
    log(f"사용자 메우기: 후보 {len(ids)} 개 → 셀 {n:,} 개 추가 (src {USER_FILL_SRC})")
    return info


if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__)
    if apply(sys.argv[1], sys.argv[2], sys.argv[3]) is None: print("넣을 것 없음")
