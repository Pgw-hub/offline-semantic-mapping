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
     (맨 아래 앞모서리 앞 15 cm 띠는 맨 아래 디딤판 높이 + 3 cm 위만 막음 — 첫 단 앞 바닥·계단참은 채움, 12/08)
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


def stair_mask(x, y, z, stair_json, margin_t=0.15, margin_l=0.10, top_extra=0.0, front_floor=False):
    """계단 모델 자리 안인 점. top_extra: 맨 위 디딤판 위로 더 막을 높이 (큰 칸 단계는 한 단 높이만큼 = 위층 바닥이 계단 위로 덮이지 않게).
    front_floor: 맨 아래 앞모서리 앞 여유(margin_t) 띠에서는 맨 아래 디딤판 높이 + 3 cm 위만 막음 — 그 앞 바닥·계단참(맨 아래 단이 계단참 높이)은 채움.
    맨 아래 단 높이로 앞으로 늘어나는 것(코 튀어나옴)은 모서리 보호(양쪽에 같은 높이 셀)가 막는다. (12/08 서울 계단참 첫 단 앞 띠)"""
    m = np.zeros(len(x), bool)
    if not stair_json or not os.path.exists(stair_json): return m
    S = json.load(open(stair_json)); ST = S.get("stairs") or ([S] if S.get("treads") else [])
    for M in ST:
        u, v = np.array(M["u"]), np.array(M["v"]); t = x * u[0] + y * u[1]; l = x * v[0] + y * v[1]
        ns = [tr["nose"] for tr in M["treads"]]; hs = [tr["h"] for tr in M["treads"]]
        t_lo = min(ns) - margin_t
        body = (t >= t_lo) & (t <= max(ns) + M["depth"] + margin_t)
        if front_floor: body &= (t >= min(ns)) | (z > min(hs) + 0.03)
        m |= (body & (l >= M["l0"] - margin_l) & (l <= M["l1"] + margin_l)
              & (z >= min(hs) - M["rise"] - 0.10) & (z <= max(hs) + 0.10 + top_extra * M["rise"]))
    return m


ZS, ZOFF = 10 ** 7, 500.0      # 열 색인: 열 순위 × ZS + (z + ZOFF) 0.1 mm 단위 → 정수 하나로 정렬해 벡터 검색


def make_index(key, z):
    """열(또는 칸) 키별 z 목록을 정수 하나로 묶어 정렬 — query 로 '그 키에 [lo, hi] 높이 셀 있음' 을 한 번에 검사."""
    o = np.lexsort((z, key)); ks = key[o]; uk = np.unique(ks)
    return uk, np.searchsorted(uk, ks) * ZS + np.round((z[o] + ZOFF) * 1e4).astype(np.int64)


def query(I, qkey, lo, hi):
    uk, comp = I; p = np.minimum(np.searchsorted(uk, qkey), len(uk) - 1); has = uk[p] == qkey; base = p * ZS
    a_ = np.searchsorted(comp, base + np.ceil((lo + ZOFF) * 1e4).astype(np.int64), "left")
    b_ = np.searchsorted(comp, base + np.floor((hi + ZOFF) * 1e4).astype(np.int64), "right")
    return has & (b_ > a_)


def coarse_pass(ix, iy, z, r, scale, stair_json, min_frac, maxres, max_slope, reach_m, chunk=20000):
    """큰 칸(scale m) 단계: 0.1 m 칸으로는 점이 모자라거나(칸당 1–3 열) 구멍이 넓어(> 30 cm) 못 채운 곳.
    칸 안 z 덩어리에 평면을 맞춰(경사로 대응) 잔차 ≤ maxres·기울기 ≤ max_slope·열 비율 ≥ min_frac·네 사분면 중 3 곳 이상에 점이
    있으면 평면, 빈 열은 그 평면 높이로. 모서리 보호는 같은 규칙(양쪽 reach_m 안에 평면 높이 셀), 거리만 칸 크기에 맞춰 늘림.
    뚫린 곳 보호: 그 0.1 m 칸 밑 60 cm 보다 깊은 곳에만 셀이 있고 바로 밑 바닥판(5–60 cm)이 안 보이면 = 위에서 내려다본 구멍(계단실 등) → 안 채움.
    계단 보호는 0.1 m 단계보다 넓게: 앞뒤·옆 30 cm, 높이는 맨 위 디딤판 + 한 단까지 (위층 바닥 평면이 맨 위 디딤판을 덮던 것 막음)."""
    nb = max(2, int(round(scale / r))); reach = max(1, int(round(reach_m / r)))
    bx = np.floor_divide(ix, nb); by = np.floor_divide(iy, nb); g = bx * C + by
    o = np.lexsort((z, g)); gs, zs = g[o], z[o]
    new = np.r_[True, (gs[1:] != gs[:-1]) | (zs[1:] - zs[:-1] > GAP)]; lab = np.empty(len(z), np.int64); lab[o] = np.cumsum(new) - 1; nl = int(lab.max()) + 1
    cx = ix - bx * nb; cy = iy - by * nb; lx = (cx - (nb - 1) / 2) * r; ly = (cy - (nb - 1) / 2) * r
    n = np.bincount(lab, minlength=nl).astype(float)
    nsub = np.bincount(np.unique(lab * (nb * nb) + cx * nb + cy) // (nb * nb), minlength=nl)
    nq = np.bincount(np.unique(lab * 4 + (cx >= nb / 2) * 2 + (cy >= nb / 2)) // 4, minlength=nl)
    cand = np.flatnonzero((nsub >= min_frac * nb * nb) & (nsub < nb * nb) & (nq >= 3) & (n >= 3))
    S = lambda w: np.bincount(lab, weights=w, minlength=nl)[cand]
    Sx, Sy, Sz, Sxx, Sxy, Syy, Sxz, Syz = S(lx), S(ly), S(z), S(lx * lx), S(lx * ly), S(ly * ly), S(lx * z), S(ly * z)
    A = np.stack([np.stack([n[cand], Sx, Sy], -1), np.stack([Sx, Sxx, Sxy], -1), np.stack([Sy, Sxy, Syy], -1)], -2) + np.eye(3) * 1e-9
    coef = np.linalg.solve(A, np.stack([Sz, Sxz, Syz], -1)[..., None])[..., 0]
    pa = np.full(nl, np.nan); pb = np.full(nl, np.nan); pc = np.full(nl, np.nan); pa[cand], pb[cand], pc[cand] = coef.T
    mres = np.full(nl, np.inf); m = np.isfinite(pa[lab]); mres[cand] = 0
    np.maximum.at(mres, lab[m], np.abs(z[m] - (pa[lab[m]] + pb[lab[m]] * lx[m] + pc[lab[m]] * ly[m])))
    sel = np.flatnonzero(np.isfinite(pa) & (mres <= maxres) & (np.hypot(pb, pc) <= max_slope))
    first = np.zeros(nl, np.int64); first[lab[::-1]] = np.arange(len(z))[::-1]
    I_col = make_index(ix * C + iy, z); I_sub = make_index(np.floor_divide(ix, 4) * C + np.floor_divide(iy, 4), z)
    di = np.repeat(np.arange(nb), nb); dj = np.tile(np.arange(nb), nb); ddx = (di - (nb - 1) / 2) * r; ddy = (dj - (nb - 1) / 2) * r
    out = []; st = dict(planes=len(sel), cand=0, edge=0, see_through=0, stair=0)
    for s0 in range(0, len(sel), chunk):
        sl = sel[s0:s0 + chunk]; gb = (bx[first[sl]] * nb)[:, None]; gc = (by[first[sl]] * nb)[:, None]
        FX = (gb + di[None]).ravel(); FY = (gc + dj[None]).ravel()
        FZ = (pa[sl][:, None] + pb[sl][:, None] * ddx[None] + pc[sl][:, None] * ddy[None]).ravel()
        PB = np.repeat(pb[sl], nb * nb); PC = np.repeat(pc[sl], nb * nb)
        k = ~query(I_col, FX * C + FY, FZ - TOL, FZ + TOL); FX, FY, FZ, PB, PC = FX[k], FY[k], FZ[k], PB[k], PC[k]; st["cand"] += len(FX)
        side = []
        for (sx, sy) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            hit = np.zeros(len(FX), bool); todo = np.arange(len(FX))
            for kk in range(1, reach + 1):
                if not len(todo): break
                zz = FZ[todo] + (PB[todo] * sx + PC[todo] * sy) * kk * r
                h = query(I_col, (FX[todo] + sx * kk) * C + FY[todo] + sy * kk, zz - TOL, zz + TOL); hit[todo[h]] = True; todo = todo[~h]
            side.append(hit)
        k = (side[0] & side[1]) | (side[2] & side[3]); st["edge"] += int((~k).sum()); FX, FY, FZ = FX[k], FY[k], FZ[k]
        sk = np.floor_divide(FX, 4) * C + np.floor_divide(FY, 4)
        k = ~(query(I_sub, sk, FZ - 50.0, FZ - 0.6) & ~query(I_sub, sk, FZ - 0.6, FZ - 0.05)); st["see_through"] += int((~k).sum()); FX, FY, FZ = FX[k], FY[k], FZ[k]
        k = ~stair_mask((FX + 0.5) * r, (FY + 0.5) * r, FZ, stair_json, margin_t=0.30, margin_l=0.30, top_extra=1.0, front_floor=True); st["stair"] += int((~k).sum()); FX, FY, FZ = FX[k], FY[k], FZ[k]
        out.append(np.c_[FX, FY, FZ])
    F = np.concatenate(out) if out else np.zeros((0, 3))
    if len(F):     # 겹친 덩어리(같은 칸 다른 높이)에서 같은 열·같은 높이 두 번 → 하나만
        q = np.c_[F[:, 0], F[:, 1], np.round(F[:, 2] / TOL)].astype(np.int64); _, u = np.unique(q, axis=0, return_index=True); F = F[np.sort(u)]
    st["added"] = len(F)
    return F[:, 0].astype(np.int64), F[:, 1].astype(np.int64), F[:, 2], st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir"); ap.add_argument("out_dir")
    ap.add_argument("--stair", help="voxel3d_stair_complete.py 의 <tiles>_stair.json — 계단 자리는 채우지 않음")
    ap.add_argument("--min-sub", type=int, default=4, help="0.1 m 칸 16 열 중 차 있어야 하는 열 수")
    ap.add_argument("--spread", type=float, default=0.06, help="덩어리 높이 퍼짐 상한 (m)")
    ap.add_argument("--reach", type=int, default=6, help="사이 채움: 양쪽 같은 높이 셀을 찾는 거리 (열 수)")
    ap.add_argument("--no-edge-guard", action="store_true", help="모서리 보호 끔 (비교용)")
    ap.add_argument("--coarse", default="", help="0.1 m 단계 뒤 큰 칸 단계, 예 '0.2,0.4' (빈 값 = 끔)")
    ap.add_argument("--coarse-min-frac", type=float, default=0.10, help="큰 칸: 차 있어야 하는 열 비율")
    ap.add_argument("--coarse-maxres", type=float, default=0.04, help="큰 칸: 평면 잔차 상한 (m)")
    ap.add_argument("--coarse-max-slope", type=float, default=0.27, help="큰 칸: 평면 기울기 상한 (tan, 0.27 ≈ 15°)")
    ap.add_argument("--coarse-reach", type=float, default=1.5, help="큰 칸: 모서리 보호 거리 = 칸 크기 × 이 값")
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
    sm = stair_mask((FX + 0.5) * r, (FY + 0.5) * r, FZ, a.stair, front_floor=True); n_stair = int(sm.sum()); FX, FY, FZ, FL = FX[~sm], FY[~sm], FZ[~sm], FL[~sm]
    n_fine = len(FX); coarse = []
    for sc in [float(s) for s in a.coarse.split(",") if s.strip()]:      # 큰 칸 단계: 앞 단계까지 채운 셀도 받침·모서리 판정에 씀
        AX, AY, AZ = np.r_[ix, FX], np.r_[iy, FY], np.r_[z, FZ]
        cx_, cy_, cz_, st = coarse_pass(AX, AY, AZ, r, sc, a.stair, a.coarse_min_frac, a.coarse_maxres, a.coarse_max_slope, sc * a.coarse_reach)
        FX, FY, FZ = np.r_[FX, cx_], np.r_[FY, cy_], np.r_[FZ, cz_]; coarse.append({"scale": sc, **st})
        print(f"  큰 칸 {sc} m: 평면 {st['planes']:,} · 빈 열 {st['cand']:,} → 모서리 {st['edge']:,} · 뚫린 곳 {st['see_through']:,} · 계단 {st['stair']:,} 뺌 → 추가 {st['added']:,}")
    I_old = np.c_[ix, iy, R["iz"].astype(np.int64)]; I_new = np.c_[FX, FY, np.floor(FZ / rz)].astype(np.int64)
    n = len(I_new)
    params = {k: v_ for k, v_ in idx.items() if k not in ("format", "record", "record_bytes", "byte_order", "index_to_world", "tile_of", "n_cells", "total_bytes", "tiles")}
    params["source_codes"] = {**idx.get("source_codes", {}), "3": "floor fill (voxel3d_floor_fill.py)"}
    params["floor_fill"] = {"min_sub": a.min_sub, "spread": a.spread, "edge_guard": not a.no_edge_guard, "reach": a.reach, "added": n, "added_fine": n_fine, "skipped_edge": n_edge, "skipped_stair": n_stair}
    if coarse: params["floor_fill"]["coarse"] = {"min_frac": a.coarse_min_frac, "maxres": a.coarse_maxres, "max_slope": a.coarse_max_slope, "reach_x": a.coarse_reach, "passes": coarse}
    write_tiles(a.out_dir, np.concatenate([I_old, I_new]), np.r_[R["count"].astype(np.int64), np.zeros(n, np.int64)],
                np.r_[R["mean_z"], FZ].astype(np.float32), np.r_[R["max_z"], FZ].astype(np.float32), np.r_[R["cls"], np.full(n, 255, np.uint8)],
                np.r_[R["src"], np.full(n, 3, np.uint8)], np.r_[R["logodds"].astype(np.float32), np.zeros(n, np.float32)], params)
    print(f"바닥 채움: 면 덩어리 {len(sel):,} 개 · 빈 열 {n_cand:,} → 모서리 보호로 뺌 {n_edge:,} · 계단 자리 뺌 {n_stair:,} → 추가 {n:,} 셀 "
          f"(+{n / len(R) * 100:.1f} %, +{n * 24 / 1e6:.1f} MB) → {a.out_dir}")


if __name__ == "__main__":
    main()
