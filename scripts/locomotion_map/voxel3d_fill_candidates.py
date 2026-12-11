#!/usr/bin/env python3
"""보행 맵 '메울까요?' 후보 찾기 — 사람이 Potree 에서 보고 메우기/두기를 고른다 (voxel3d_user_fill.py 가 로봇 패키지에 반영).

자동 바닥 채움(voxel3d_floor_fill.py)은 계단 끝을 늘리지 않으려고 보수적이라, 넓은 구멍·점이 성긴 곳이 남는다. 여기서는
그런 곳을 찾아 후보로 내놓기만 하고 맵은 바꾸지 않는다.

  영역   바닥 = 매핑 경로(graph/keyframes_tum.txt) 바로 밑 0.1 m 바닥 조각에서 시작해, 4 이웃 높이 차 ≤ 4 cm 로 이어진 조각만
         (책상·칸막이·상자 윗면은 높이가 끊겨 안 들어옴) + 면마다 그 면이 둘러싼 4 m² 이하 구멍(높이 = 가까운 바닥 조각).
         벽·기둥·가구(바닥 위 10 cm–1.5 m 셀)가 0.5 m² 이하로 둘러싼 안쪽(기둥 속)은 후보에서 뺀다.
  조회   2.5 cm 열마다 로봇 GroundCheck 처럼 (면 높이 + 0.1 m) 아래 가장 높은 셀 → ok(LiDAR) / 채움 / 아래로 / 빈칸 / 높음 / 계단
  후보   hole   '아래로·빈칸' 열이 모인 덩어리 (5 cm 안 조각은 하나로), ≥ 0.04 m²
         sparse 0.2 m 칸에서 LiDAR 로 읽히는 열이 35 % 미만이고 빈 열이 남은 칸들의 덩어리, ≥ 0.12 m² (hole 열은 뺌)
  판정   둘레 30 cm 의 바닥 열로 평면을 맞춤(메울 높이), 둘레 8 방향 중 바닥이 있는 방향 수(둘러싸임),
         계단 모델 30 cm 안(계단 근처), 밑 60 cm 보다 깊은 곳만 보이고 바로 밑 바닥판이 안 보임(뚫린 곳 의심)
         둘레가 벽·물체인 비율, 위에 물체가 덮인 비율(가구 밑)
         → 추천 fill (둘러싸임 ≥ 7·뚫림 < 20 %·계단 아님·가구 밑 아님) / check / skip (계단 근처·뚫림 ≥ 50 %·둘레 60 % 이상 물체)
출력 compiled/locomotion/fill_candidates.json (목록·윤곽·판정) + fill_candidates.npz (후보별 메울 열 ix iy z id)
     + fill_candidates.bin (Potree 미리보기: float32 x y z + int32 id, 16 B)
사용: voxel3d_fill_candidates.py <map_root>
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voxel3d_stair_complete import read_tiles
from voxel3d_floor_fill import stair_mask, make_index, query, ZS, ZOFF, C

OK, FILLED, LOW, EMPTY, HIGH, STAIR = range(6)


def tiles_sig(tiles):
    return hashlib.sha1(open(os.path.join(tiles, "index.json"), "rb").read()).hexdigest()[:16]


def top_below(I, key, maxz):
    """열마다 maxz 아래 가장 높은 셀의 (정렬 순서) 위치, 없으면 -1."""
    uk, comp = I; p = np.minimum(np.searchsorted(uk, key), len(uk) - 1); has = uk[p] == key
    j = np.searchsorted(comp, p * ZS + np.floor((maxz + ZOFF) * 1e4).astype(np.int64), "right") - 1
    ok = has & (j >= 0); ok[ok] &= comp[j[ok]] >= p[ok] * ZS
    return np.where(ok, j, -1)


def outline(cx, cy, r, z):
    """후보 열 → 0.1 m 칸 윤곽 선분 [[x1,y1,x2,y2],…] (Potree 에 그림)."""
    bx = np.floor_divide(cx, 4); by = np.floor_divide(cy, 4); x0, y0 = bx.min() - 1, by.min() - 1
    M = np.zeros((bx.max() - x0 + 2, by.max() - y0 + 2), bool); M[bx - x0, by - y0] = True; seg = []; s = 4 * r
    for (i, j) in np.argwhere(M):
        X, Y = (i + x0) * s, (j + y0) * s
        if not M[i - 1, j]: seg.append([X, Y, X, Y + s])
        if not M[i + 1, j]: seg.append([X + s, Y, X + s, Y + s])
        if not M[i, j - 1]: seg.append([X, Y, X + s, Y])
        if not M[i, j + 1]: seg.append([X, Y + s, X + s, Y + s])
    return np.round(np.array(seg), 3).tolist()


def floor_groups(ix, iy, z):
    """0.1 m 칸(4×4 열) 안 셀을 z 로 정렬해 3 cm 넘게 벌어지면 나눈 덩어리 중 높이 퍼짐 ≤ 6 cm 인 것 = 바닥 조각 후보."""
    bx = np.floor_divide(ix, 4); by = np.floor_divide(iy, 4); g = bx * C + by; o = np.lexsort((z, g)); gs, zz = g[o], z[o]
    new = np.r_[True, (gs[1:] != gs[:-1]) | (zz[1:] - zz[:-1] > 0.03)]; lab = np.cumsum(new) - 1; nl = int(lab[-1]) + 1
    zmin = np.full(nl, np.inf); zmax = np.full(nl, -np.inf); np.minimum.at(zmin, lab, zz); np.maximum.at(zmax, lab, zz)
    first = np.flatnonzero(new); h = np.bincount(lab, weights=zz) / np.bincount(lab)
    ok = zmax - zmin <= 0.06
    return bx[o][first][ok], by[o][first][ok], h[ok]


def grow_floors(GX, GY, GH, KF, log):
    """매핑 경로 밑 바닥 조각에서 시작해, 4 이웃 0.1 m 칸 높이 차 ≤ 4 cm 로 이어진 조각만 = 바닥 (책상·칸막이·상자 윗면은 높이가 끊겨 빠짐)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    key = GX * C + GY; I = make_index(key, GH); n = len(GX); rows, cols = [], []
    uk, comp = I; o = np.lexsort((GH, key))                                   # comp 순서 → 조각 번호
    for dx, dy in ((1, 0), (0, 1)):
        q = (GX + dx) * C + GY + dy; p = np.minimum(np.searchsorted(uk, q), len(uk) - 1); has = uk[p] == q
        lo = np.searchsorted(comp, p * ZS + np.ceil((GH - 0.04 + ZOFF) * 1e4).astype(np.int64), "left")
        hi = np.searchsorted(comp, p * ZS + np.floor((GH + 0.04 + ZOFF) * 1e4).astype(np.int64), "right")
        m = has & (hi > lo); rows.append(np.flatnonzero(m)); cols.append(o[lo[m]])
    r_, c_ = np.concatenate(rows), np.concatenate(cols)
    ncomp, lab = connected_components(coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(n, n)), directed=False)
    seed = np.zeros(ncomp, bool)
    for x, y, zk in KF:                                                     # 키프레임 밑 0.15–2.0 m 의 가장 높은 조각 (±0.15 m)
        bx, by = int(np.floor(x / 0.1)), int(np.floor(y / 0.1)); best = None
        for ddx in (-1, 0, 1):
            for ddy in (-1, 0, 1):
                qk = (bx + ddx) * C + by + ddy; p = np.searchsorted(uk, qk)
                if p >= len(uk) or uk[p] != qk: continue
                a_ = np.searchsorted(comp, p * ZS + np.ceil((zk - 2.0 + ZOFF) * 1e4).astype(np.int64)); b_ = np.searchsorted(comp, p * ZS + np.floor((zk - 0.15 + ZOFF) * 1e4).astype(np.int64), "right")
                if b_ > a_ and (best is None or GH[o[b_ - 1]] > GH[best]): best = o[b_ - 1]
        if best is not None: seed[lab[best]] = True
    keep = seed[lab]; log(f"  바닥: 경로 밑에서 키운 면 {int(seed.sum())} 개, 0.1 m 조각 {int(keep.sum()):,} / {n:,}")
    return keep, lab


def build(root, log=print, max_hole_m2=4.0):
    comp = os.path.join(root, "compiled"); T = os.path.join(comp, "locomotion", "tiles"); SJ = os.path.join(comp, "locomotion", "tiles_stair.json")
    SJ = SJ if os.path.exists(SJ) else None
    kf = os.path.join(root, "graph", "keyframes_tum.txt")
    if not os.path.exists(kf): raise SystemExit("graph/keyframes_tum.txt 없음 — 바닥을 키울 매핑 경로가 필요")
    KF = np.loadtxt(kf, usecols=(1, 2, 3), ndmin=2)
    idx, R = read_tiles(T); r = idx["res_xy"]; n = 4
    ix = R["ix"].astype(np.int64); iy = R["iy"].astype(np.int64)
    z = np.where(R["max_z"] - R["mean_z"] > 0.03, R["max_z"], R["mean_z"]).astype(np.float64)
    o = np.lexsort((z, ix * C + iy)); zs, srcs = z[o], R["src"][o]; I = make_index(ix * C + iy, z)
    # ── 영역: 경로에서 키운 바닥 0.1 m 조각 + 면마다 그 면이 둘러싼 4 m² 이하 구멍 (구멍 높이 = 가까운 바닥 조각 높이)
    GX, GY, GH = floor_groups(ix, iy, z); keep, lab = grow_floors(GX, GY, GH, KF, log)
    GX, GY, GH, GL = GX[keep], GY[keep], GH[keep], lab[keep]; bi, bj, bh, bl = [GX], [GY], [GH], [GL]; added = 0
    for L in np.unique(GL):
        m = GL == L
        if m.sum() < 25: continue
        i0, j0 = GX[m].min() - 1, GY[m].min() - 1; M = np.zeros((GX[m].max() - i0 + 2, GY[m].max() - j0 + 2), bool); M[GX[m] - i0, GY[m] - j0] = True
        Hm = np.zeros(M.shape); Hm[GX[m] - i0, GY[m] - j0] = GH[m]
        hl, nh = ndimage.label(ndimage.binary_fill_holes(M) & ~M)
        if not nh: continue
        sz = np.bincount(hl.ravel()); ok_ = np.flatnonzero(sz * 0.01 <= max_hole_m2); ok_ = ok_[ok_ > 0]
        P = np.argwhere(np.isin(hl, ok_))
        if not len(P): continue
        _, (ni, nj) = ndimage.distance_transform_edt(~M, return_indices=True)
        bi.append(P[:, 0] + i0); bj.append(P[:, 1] + j0); bh.append(Hm[ni[P[:, 0], P[:, 1]], nj[P[:, 0], P[:, 1]]]); bl.append(np.full(len(P), L)); added += len(P)
    bi, bj, bh, bl = map(np.concatenate, (bi, bj, bh, bl))
    log(f"  바닥 영역 {len(bi) * 0.01:.1f} m² (그중 둘러싸인 구멍 {added * 0.01:.1f} m²)")
    # ── 2.5 cm 열 조회 (높이 = 그 0.1 m 바닥 조각 높이)
    di = np.repeat(np.arange(n), n); dj = np.tile(np.arange(n), n)
    X = (bi[:, None] * n + di[None]).ravel(); Y = (bj[:, None] * n + dj[None]).ravel(); H = np.repeat(bh, n * n); FLR = np.repeat(bl, n * n)
    j = top_below(I, X * C + Y, H + 0.1); got = j >= 0; zr = np.full(len(X), np.nan); zr[got] = zs[j[got]]; sr = np.zeros(len(X), np.uint8); sr[got] = srcs[j[got]]
    d = zr - H; c = np.full(len(X), EMPTY, np.uint8)
    c[np.abs(d) <= 0.05] = OK; c[(np.abs(d) <= 0.05) & (sr != 1)] = FILLED; c[d < -0.05] = LOW; c[d > 0.05] = HIGH
    c[stair_mask((X + 0.5) * r, (Y + 0.5) * r, H, SJ, margin_t=0.05, margin_l=0.05)] = STAIR
    # 물체: 바닥 위 10 cm–1.5 m 에 셀이 있는 열(벽·기둥·가구). 물체가 작게(≤ 0.5 m²) 둘러싼 안쪽(기둥 속 등)은 후보에서 뺌
    above = query(I, X * C + Y, H + 0.1, H + 1.5); inside = np.zeros(len(X), bool)
    for L in np.unique(FLR):
        ids = np.flatnonzero(FLR == L); x0, y0 = X[ids].min() - 1, Y[ids].min() - 1
        O = np.zeros((X[ids].max() - x0 + 2, Y[ids].max() - y0 + 2), bool); O[X[ids][above[ids]] - x0, Y[ids][above[ids]] - y0] = True
        hl, nh = ndimage.label(ndimage.binary_fill_holes(O) & ~O)
        if nh:
            sz = np.bincount(hl.ravel()); small = np.flatnonzero(sz * r * r <= 0.5); small = small[small > 0]
            inside[ids] = np.isin(hl[X[ids] - x0, Y[ids] - y0], small)
    c[inside & ((c == LOW) | (c == EMPTY))] = HIGH                      # 후보 아님 (물체 속)
    CI = np.floor_divide(X, 8) * C + np.floor_divide(Y, 8); _, CI = np.unique(CI * 64 + (FLR % 64), return_inverse=True)   # 0.2 m 칸 (성김 판정)
    # ── 후보
    I_sub = make_index(np.floor_divide(ix, 4) * C + np.floor_divide(iy, 4), z)
    cands = []; FX, FY, FZ, FI = [], [], [], []
    def judge(sel, typ):
        cx, cy, hz = X[sel], Y[sel], H[sel]; lv_ = float(np.median(hz)); x0, y0 = cx.min() - 14, cy.min() - 14
        M = np.zeros((cx.max() - x0 + 15, cy.max() - y0 + 15), bool); M[cx - x0, cy - y0] = True; ring = ndimage.binary_dilation(M, iterations=12) & ~M
        inb = (X >= x0) & (X < x0 + M.shape[0]) & (Y >= y0) & (Y < y0 + M.shape[1]); rs = np.flatnonzero(inb & (c <= FILLED) & (np.abs(H - lv_) < 0.2))
        rs = rs[ring[X[rs] - x0, Y[rs] - y0]]
        if len(rs) and (c[rs] == OK).sum() >= 20: rs = rs[c[rs] == OK]          # LiDAR 로 읽힌 둘레를 우선
        px, py = (X[rs] + 0.5) * r, (Y[rs] + 0.5) * r; mx, my = ((cx + 0.5) * r).mean(), ((cy + 0.5) * r).mean()
        if len(rs) >= 20:
            A = np.c_[np.ones(len(rs)), px - mx, py - my]; co = np.linalg.lstsq(A, zr[rs], rcond=None)[0]; res = zr[rs] - A @ co
            k2 = np.abs(res) < 0.02
            if k2.sum() >= 15: co = np.linalg.lstsq(A[k2], zr[rs][k2], rcond=None)[0]
            if np.hypot(co[1], co[2]) > 0.27: co = np.array([np.median(zr[rs]), 0.0, 0.0])
        else: co = np.array([float(np.median(zr[rs])) if len(rs) else lv_, 0.0, 0.0])
        ang = np.arctan2(py - my, px - mx); sec = np.bincount(((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8, minlength=8); nsec = int((sec >= 3).sum())
        zf = co[0] + co[1] * ((cx + 0.5) * r - mx) + co[2] * ((cy + 0.5) * r - my)
        sk = np.floor_divide(cx, 4) * C + np.floor_divide(cy, 4)
        see = float(np.mean(query(I_sub, sk, zf - 50.0, zf - 0.6) & ~query(I_sub, sk, zf - 0.6, zf - 0.05)))
        rb = ndimage.binary_dilation(M, iterations=2) & ~M; rr = np.flatnonzero(inb); rr = rr[rb[X[rr] - x0, Y[rr] - y0]]
        obst = float(np.mean(above[rr])) if len(rr) else 0.0; cover = float(np.mean(above[sel]))
        near = bool(stair_mask((cx + 0.5) * r, (cy + 0.5) * r, zf, SJ, margin_t=0.30, margin_l=0.30, top_extra=1.0).any())
        pd = float(np.min(np.hypot(KF[:, 0] - mx, KF[:, 1] - my))) if len(KF) else None
        why = []
        if near: why.append("계단 모델 30 cm 안")
        if see >= 0.2: why.append(f"밑이 뚫려 보임 {see * 100:.0f} %")
        if nsec < 7: why.append(f"둘레 바닥 {nsec}/8 방향만 (끝·벽 쪽)")
        if len(rs) < 20: why.append("둘레 바닥 점이 적어 높이 불확실")
        if obst >= 0.6: why.append(f"둘레 {obst * 100:.0f} % 가 벽·물체")
        if cover >= 0.5: why.append(f"위에 물체 {cover * 100:.0f} % (가구 밑)")
        rec = "skip" if near or see >= 0.5 or obst >= 0.6 else ("fill" if nsec >= 7 and see < 0.2 and len(rs) >= 20 and cover < 0.5 else "check")
        cid = len(cands)
        cands.append({"id": cid, "type": typ, "rec": rec, "why": why, "level_z": round(lv_, 2), "center": [round(mx, 2), round(my, 2), round(float(np.median(zf)), 2)],
                      "area_m2": round(len(sel) * r * r, 2), "columns": int(len(sel)), "fill_z": [round(float(zf.min()), 3), round(float(zf.max()), 3)],
                      "plane_slope_deg": round(float(np.degrees(np.arctan(np.hypot(co[1], co[2])))), 1), "ring_columns": int(len(rs)), "sectors": nsec,
                      "see_through": round(see, 2), "near_stair": near, "ring_obstacle": round(obst, 2), "covered": round(cover, 2), "path_dist_m": None if pd is None else round(pd, 2),
                      "outline": outline(cx, cy, r, 0), "outline_z": round(float(np.median(zf)) + 0.02, 3)})
        FX.append(cx); FY.append(cy); FZ.append(zf); FI.append(np.full(len(cx), cid))
    used = np.zeros(len(X), bool)
    for li in np.unique(FLR):
        m = (FLR == li) & ((c == LOW) | (c == EMPTY))
        if m.sum() < 64: continue
        ids = np.flatnonzero(m); x0, y0 = X[ids].min(), Y[ids].min(); G = np.zeros((X[ids].max() - x0 + 1, Y[ids].max() - y0 + 1), bool); G[X[ids] - x0, Y[ids] - y0] = True
        lab, nl = ndimage.label(ndimage.binary_dilation(G, iterations=2), structure=np.ones((3, 3))); cl = lab[X[ids] - x0, Y[ids] - y0]
        cnt = np.bincount(cl, minlength=nl + 1)
        for q in np.flatnonzero(cnt >= 64):
            if q == 0: continue
            sel = ids[cl == q]; used[sel] = True; judge(sel, "hole")
    # sparse: 0.2 m 칸 LiDAR 비율 < 35 % 이고 hole 아닌 빈 열이 남은 칸
    nci = CI.max() + 1
    lid = np.bincount(CI, weights=(c == OK).astype(float), minlength=nci); nst = np.bincount(CI, weights=(c != STAIR).astype(float), minlength=nci)
    gap = np.bincount(CI, weights=(((c == LOW) | (c == EMPTY)) & ~used).astype(float), minlength=nci)
    sp = (nst > 0) & (lid < 0.35 * nst) & (gap >= 3)
    cell_i = np.zeros(nci, np.int64); cell_j = np.zeros(nci, np.int64); cell_f = np.zeros(nci, np.int64)
    cell_i[CI] = np.floor_divide(X, 8); cell_j[CI] = np.floor_divide(Y, 8); cell_f[CI] = FLR
    for li in np.unique(cell_f[sp]):
        cs = np.flatnonzero(sp & (cell_f == li))
        if len(cs) < 3: continue
        i0, j0 = cell_i[cs].min(), cell_j[cs].min(); G = np.zeros((cell_i[cs].max() - i0 + 1, cell_j[cs].max() - j0 + 1), bool); G[cell_i[cs] - i0, cell_j[cs] - j0] = True
        lab2, nl = ndimage.label(G, structure=np.ones((3, 3))); cl = lab2[cell_i[cs] - i0, cell_j[cs] - j0]
        for q in range(1, nl + 1):
            cells = cs[cl == q]
            if len(cells) < 3: continue
            sel = np.flatnonzero(np.isin(CI, cells) & ((c == LOW) | (c == EMPTY)) & ~used)
            if len(sel) >= 16: judge(sel, "sparse")
    order = {"fill": 0, "check": 1, "skip": 2}
    cands.sort(key=lambda q: (order[q["rec"]], -q["area_m2"]))
    remap = {q["id"]: k for k, q in enumerate(cands)}
    for k, q in enumerate(cands): q["id"] = k
    out = os.path.join(comp, "locomotion"); sig = tiles_sig(T)
    if cands:
        np.savez_compressed(os.path.join(out, "fill_candidates.npz"), ix=np.concatenate(FX).astype(np.int32), iy=np.concatenate(FY).astype(np.int32),
                            z=np.concatenate(FZ).astype(np.float32), id=np.vectorize(remap.get)(np.concatenate(FI)).astype(np.int32), tiles_sig=sig)
        pv = np.zeros(sum(len(a) for a in FX), np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("id", "<i4")]))   # Potree 미리보기: 메울 열 중심
        pv["x"] = (np.concatenate(FX) + 0.5) * r; pv["y"] = (np.concatenate(FY) + 0.5) * r; pv["z"] = np.concatenate(FZ); pv["id"] = np.vectorize(remap.get)(np.concatenate(FI))
        pv.tofile(os.path.join(out, "fill_candidates.bin"))
    S = {"made": time.strftime("%Y-%m-%d %H:%M"), "tiles_sig": sig, "res": r, "floor_area_m2": round(len(bi) * 0.01, 1), "enclosed_holes_m2": round(added * 0.01, 1),
         "rules": "hole ≥ 0.04 m² of columns reading > 5 cm lower or empty; sparse = 0.2 m cells with < 35 % LiDAR columns; rec fill = ≥ 7/8 sides floor, < 20 % see-through, not within 30 cm of a stair model",
         "candidates": cands}
    tmp = os.path.join(out, "fill_candidates.json.tmp"); json.dump(S, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, os.path.join(out, "fill_candidates.json"))
    nb = {k: sum(q["rec"] == k for q in cands) for k in order}
    log(f"  메울 후보 {len(cands)} 개 (구멍 {sum(q['type'] == 'hole' for q in cands)}, 성김 {sum(q['type'] == 'sparse' for q in cands)}) · 추천 메우기 {nb['fill']} · 확인 {nb['check']} · 두기 {nb['skip']} "
        f"· 넓이 {sum(q['area_m2'] for q in cands):.1f} m² → compiled/locomotion/fill_candidates.json")
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("root"); a = ap.parse_args()
    S = build(os.path.abspath(a.root))
    for q in S["candidates"][:40]:
        print(f"  #{q['id']:3d} {q['type']:6s} {q['rec']:5s} z {q['level_z']:+6.2f} ({q['center'][0]:+6.2f},{q['center'][1]:+6.2f}) {q['area_m2']:5.2f} m²  둘레 {q['sectors']}/8  뚫림 {q['see_through']:.2f}  "
              f"경로 {q['path_dist_m']} m  {' · '.join(q['why'])}")
