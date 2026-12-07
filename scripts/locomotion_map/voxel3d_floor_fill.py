#!/usr/bin/env python3
"""voxel3d_tiles v2 → 같은 형식 + 바닥 빈칸 채움 셀(src=3). 계단 디딤판 채움(voxel3d_stair_complete.py) 뒤에 돌린다.

LiDAR 점이 2.5 cm 격자보다 성겨서 평지에도 2.5 cm 열이 군데군데 비고, 로봇이 그 열을 조회하면 NaN 이거나 그 아래
(다른 층)를 읽는다. 예전 평탄 채움(build_voxel3d --fill-flat)은 0.1 m 발자국을 통째로 펴서 계단 코를 앞으로 7.5 cm
늘렸다(그레이팅 46.5° 사전맵 실패 원인 후보). 여기서는 다음만 채운다.

  1) 면 덩어리: 0.1 m xy 칸(4×4 열) 안 셀을 z 로 정렬해 3 cm 넘게 벌어지면 나눈 덩어리.
     열 16 개 중 --min-sub(4) 개 이상 차 있고 높이 퍼짐 ≤ --spread(6 cm) 인 덩어리만 = 국소 수평면
     (12/08 8→4·3→6 cm: 서울 1층처럼 바닥이 두껍게·두 겹으로 찍힌 곳도 잡도록. 6 cm 이하 턱은 한 덩어리로 묶일 수 있음)
  2) 빈 열: 그 덩어리 높이 ±3 cm 에 셀이 없는 열을 덩어리 평균 높이로
  3) 모서리 보호(사이 채움): 빈 열의 양쪽(x 방향 둘 다 또는 y 방향 둘 다, 각 --reach(6) 열 = 15 cm 안)에 같은 높이 셀이
     있을 때만 채움 — 면 안쪽 구멍은 채우고, 면 끝 너머(계단 코·턱·플랫폼 끝 밖)는 한쪽이 비어 있어 늘어나지 않는다.
     (아래 단 유무로 판정하면 바닥 밑 20–30 cm 의 아래층 천장 셀 때문에 평지도 막힘)
  4) 계단 보호: 계단 모델(_stair.json) 자리(앞모서리 범위 ±15 cm × 폭 ±10 cm × 높이 범위)는 채우지 않음
     (디딤판은 이미 계단 채움이 모델로 채웠다)
사용: voxel3d_floor_fill.py <in_tiles> <out_tiles> [--stair tiles_stair.json] [--min-sub 4] [--spread 0.06] [--reach 6]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_voxel3d_from_pcd import write_tiles
from voxel3d_stair_complete import read_tiles

C = 2000003
GAP, TOL = 0.03, 0.03


def stair_mask(x, y, z, stair_json):
    """계단 모델 자리 안인 점."""
    m = np.zeros(len(x), bool)
    if not stair_json or not os.path.exists(stair_json): return m
    S = json.load(open(stair_json)); ST = S.get("stairs") or ([S] if S.get("treads") else [])
    for M in ST:
        u, v = np.array(M["u"]), np.array(M["v"]); t = x * u[0] + y * u[1]; l = x * v[0] + y * v[1]
        ns = [tr["nose"] for tr in M["treads"]]; hs = [tr["h"] for tr in M["treads"]]
        m |= ((t >= min(ns) - 0.15) & (t <= max(ns) + M["depth"] + 0.15) & (l >= M["l0"] - 0.10) & (l <= M["l1"] + 0.10)
              & (z >= min(hs) - M["rise"] - 0.10) & (z <= max(hs) + 0.10))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir"); ap.add_argument("out_dir")
    ap.add_argument("--stair", help="voxel3d_stair_complete.py 의 <tiles>_stair.json — 계단 자리는 채우지 않음")
    ap.add_argument("--min-sub", type=int, default=4, help="0.1 m 칸 16 열 중 차 있어야 하는 열 수")
    ap.add_argument("--spread", type=float, default=0.06, help="덩어리 높이 퍼짐 상한 (m)")
    ap.add_argument("--reach", type=int, default=6, help="사이 채움: 양쪽 같은 높이 셀을 찾는 거리 (열 수)")
    ap.add_argument("--no-edge-guard", action="store_true", help="모서리 보호 끔 (비교용)")
    a = ap.parse_args()
    idx, R = read_tiles(a.in_dir); r, rz = idx["res_xy"], idx["res_z"]; nxy = max(2, int(round(0.1 / r)))
    ix = R["ix"].astype(np.int64); iy = R["iy"].astype(np.int64)
    z = np.where(R["max_z"] - R["mean_z"] > 0.03, R["max_z"], R["mean_z"]).astype(np.float64)
    # 1) 0.1 m 칸 안 z 덩어리
    g = np.floor_divide(ix, nxy) * C + np.floor_divide(iy, nxy); o = np.lexsort((z, g)); gs, zs = g[o], z[o]
    new = np.r_[True, (gs[1:] != gs[:-1]) | (zs[1:] - zs[:-1] > GAP)]; lab_s = np.cumsum(new) - 1; lab = np.empty_like(lab_s); lab[o] = lab_s
    nl = int(lab_s[-1]) + 1; cnt = np.bincount(lab, minlength=nl)
    zmin = np.full(nl, np.inf); zmax = np.full(nl, -np.inf); np.minimum.at(zmin, lab, z); np.maximum.at(zmax, lab, z); zmean = np.bincount(lab, weights=z, minlength=nl) / cnt
    sub = np.unique(lab * (nxy * nxy) + (ix % nxy) * nxy + (iy % nxy)); nsub = np.bincount(sub // (nxy * nxy), minlength=nl)
    ok = (nsub >= a.min_sub) & (nsub < nxy * nxy) & (zmax - zmin <= a.spread)
    sel = np.flatnonzero(ok); first = np.zeros(nl, np.int64); first[lab[::-1]] = np.arange(len(z))[::-1]
    gx = np.floor_divide(ix[first[sel]], nxy) * nxy; gy = np.floor_divide(iy[first[sel]], nxy) * nxy
    di = np.repeat(np.arange(nxy), nxy); dj = np.tile(np.arange(nxy), nxy)
    FX = (gx[:, None] + di[None]).ravel(); FY = (gy[:, None] + dj[None]).ravel(); FZ = np.repeat(zmean[sel], nxy * nxy); FL = np.repeat(sel, nxy * nxy)
    # 열별 z 목록 (정렬) — 2) 같은 높이 셀 있음, 3) 아래 단 있음
    key = ix * C + iy; o2 = np.lexsort((z, key)); ks, kz = key[o2], z[o2]

    def any_in(qx, qy, lo, hi):
        q = qx * C + qy; a_ = np.searchsorted(ks, q, "left"); b_ = np.searchsorted(ks, q, "right"); out = np.zeros(len(q), bool)
        nz = np.flatnonzero(b_ > a_)
        for n in nz:
            zz = kz[a_[n]:b_[n]]; j = np.searchsorted(zz, lo[n], "left"); out[n] = j < len(zz) and zz[j] <= hi[n]
        return out

    need = ~any_in(FX, FY, FZ - TOL, FZ + TOL); FX, FY, FZ, FL = FX[need], FY[need], FZ[need], FL[need]; n_cand = len(FX)
    n_edge = 0
    if not a.no_edge_guard:
        side = {}
        for (sx, sy) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            hit = np.zeros(len(FX), bool)
            for k in range(1, a.reach + 1): hit |= any_in(FX + sx * k, FY + sy * k, FZ - TOL, FZ + TOL)
            side[(sx, sy)] = hit
        inside = (side[(1, 0)] & side[(-1, 0)]) | (side[(0, 1)] & side[(0, -1)])
        n_edge = int((~inside).sum()); FX, FY, FZ, FL = FX[inside], FY[inside], FZ[inside], FL[inside]
    sm = stair_mask((FX + 0.5) * r, (FY + 0.5) * r, FZ, a.stair); n_stair = int(sm.sum()); FX, FY, FZ, FL = FX[~sm], FY[~sm], FZ[~sm], FL[~sm]
    I_old = np.c_[ix, iy, R["iz"].astype(np.int64)]; I_new = np.c_[FX, FY, np.floor(FZ / rz)].astype(np.int64)
    n = len(I_new)
    params = {k: v_ for k, v_ in idx.items() if k not in ("format", "record", "record_bytes", "byte_order", "index_to_world", "tile_of", "n_cells", "total_bytes", "tiles")}
    params["source_codes"] = {**idx.get("source_codes", {}), "3": "floor fill (voxel3d_floor_fill.py)"}
    params["floor_fill"] = {"min_sub": a.min_sub, "spread": a.spread, "edge_guard": not a.no_edge_guard, "reach": a.reach, "added": n, "skipped_edge": n_edge, "skipped_stair": n_stair}
    write_tiles(a.out_dir, np.concatenate([I_old, I_new]), np.r_[R["count"].astype(np.int64), np.zeros(n, np.int64)],
                np.r_[R["mean_z"], FZ].astype(np.float32), np.r_[R["max_z"], FZ].astype(np.float32), np.r_[R["cls"], np.full(n, 255, np.uint8)],
                np.r_[R["src"], np.full(n, 3, np.uint8)], np.r_[R["logodds"].astype(np.float32), np.zeros(n, np.float32)], params)
    print(f"바닥 채움: 면 덩어리 {len(sel):,} 개 · 빈 열 {n_cand:,} → 모서리 보호로 뺌 {n_edge:,} · 계단 자리 뺌 {n_stair:,} → 추가 {n:,} 셀 "
          f"(+{n / len(R) * 100:.1f} %, +{n * 24 / 1e6:.1f} MB) → {a.out_dir}")


if __name__ == "__main__":
    main()
