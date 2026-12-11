#!/usr/bin/env python3
"""웨이포인트 후보: 지도 점 중 '로봇이 올라설 수 있는 면' 의 점 (Potree 웨이포인트 찍기 · 저장 검사용).

출력 compiled/potree/walkable.bin + walkable.json
  walkable.bin  레코드 13 B: float32 x y z (지도 점 그대로 — navigation_map.pcd 의 실제 점) + uint8 class (main_map_semantic 라벨, 255 = 없음)
  walkable.json 개수 · 기준 · 클래스 이름

로봇 nav3d 그래프(raisin_navigation3d_plugin)를 흉내 낸 근사다. 플러그인 소스·파라미터가 이 저장소에 없어서
drop_unseen_tops.py 에 적힌 기준(clearance_low/high 0.03/0.75 m)과 로봇 크기로 다시 계산한다:
  ① 면: 0.1 m 기둥에서 바로 위 low~high m 사이에 다른 점이 없는 점 (navigation_map.pcd = 천장 윗면을 뺀 메인 맵)
  ② 몸통 자리: 반경 BODY_R 안 기둥에 면 위 BODY_LO~high m 사이의 점이 없음 (벽·기둥·가구 바로 옆은 안 됨)
  ③ 받침: 반경 BODY_R 안 기둥의 SUPPORT_FRAC 이상에 높이 차 STEP m 안의 면이 있음 (담장 위·볼라드 위 같은 좁은 윗면 제외)
  ④ 이어짐: 0.2 m 칸 단위로 높이 차 STEP m 안의 이웃끼리 이어서, 로봇 매핑 경로(키프레임 아래 면)가 닿은 덩어리만 남김
     (지붕·차 위·나무 위처럼 로봇이 갈 수 없는 곳은 경로와 이어지지 않아 빠진다)
  ⑤ 의미 라벨이 장애물(tree · car · person 등 role obstacle/dynamic)인 점은 뺀다
0.2 m 칸·높이 층마다 점 하나(그 칸에서 가장 높은 면 점)를 남긴다.

사용: walkable_surface.py <세션 폴더>
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import json, os, sys, time
import numpy as np
from package.robot_map_package import read_pcd_xyz
from package.auto_waypoints import read_tum_xyz

CLEAR_LO, CLEAR_HI = 0.03, 0.75      # nav3d clearance_low/high (drop_unseen_tops.py 와 같은 값)
COL = 0.1                            # 면 찾기 기둥 크기
CELL = 0.2                           # 남길 점 간격 · 이어짐 계산 칸
BODY_R, BODY_LO = 0.3, 0.25          # 로봇 반폭 0.25 m + 여유 · 이 높이 아래는 경사·턱으로 봄
STEP = 0.25                          # 이웃 면 높이 차 (계단 한 단 ~0.17 m)
SUPPORT_FRAC = 0.5
SEED_R, SEED_DZ = 0.6, (0.1, 1.6)    # 키프레임(라이다 높이) 아래 이 범위의 면 = 로봇이 밟은 곳
ZQ = 0.01                            # 높이 정수화 (1 cm)


def colkey(ix, iy):
    """기둥 키 32 bit (칸 번호 ±32767 — 0.1 m 칸이면 ±3.2 km). 뒤에 << 24 | 높이 를 붙여도 int64 안."""
    return ((ix.astype(np.int64) + (1 << 15)) << 16) | (iy.astype(np.int64) + (1 << 15))


def any_in_band(K, keys, lo, hi):
    """정렬된 K(기둥키<<24 | zq) 에서 keys 기둥의 zq ∈ [lo, hi] 점 개수."""
    a = np.searchsorted(K, (keys << 24) | np.clip(lo, 0, (1 << 24) - 1), "left")
    b = np.searchsorted(K, (keys << 24) | np.clip(hi, 0, (1 << 24) - 1), "right")
    return b - a


def build(root, log=print):
    from scipy.sparse import coo_matrix                    # 만들 때만 scipy 필요 — 포털(off_surface)은 scipy 없는 환경에서도 돈다
    from scipy.sparse.csgraph import connected_components
    comp = os.path.join(root, "compiled"); t0 = time.time()
    nav = os.path.join(comp, "nav3d", "navigation_map.pcd")
    src = nav if os.path.exists(nav) else os.path.join(comp, "main_map", "main_map.pcd")
    P = read_pcd_xyz(src).astype(np.float32); log(f"점 {len(P):,} ({os.path.relpath(src, root)})")
    z0 = float(P[:, 2].min()) - 1.0
    zq = ((P[:, 2] - z0) / ZQ).astype(np.int64)
    ix = np.floor(P[:, 0] / COL).astype(np.int64); iy = np.floor(P[:, 1] / COL).astype(np.int64)
    if np.abs(ix).max() > 32000 or np.abs(iy).max() > 32000 or zq.max() >= (1 << 24): sys.exit("지도 범위가 너무 큼 (±3.2 km · 높이 160 km 안)")
    ck = colkey(ix, iy); K = (ck << 24) | zq
    o = np.argsort(K, kind="stable"); K = K[o]; P = P[o]; zq = zq[o]; ix = ix[o]; iy = iy[o]; ck = ck[o]
    # ① 기둥에서 위로 다음 점까지 high 이상 비어 있는 점 (같은 면 안 low 이하 간격은 '위 점' 으로 안 봄 → 그 면의 맨 위 점만 남음)
    nxt = np.r_[zq[1:], 0]; same = np.r_[ck[1:] == ck[:-1], False]
    gap = np.where(same, nxt - zq, 1 << 30)
    top = gap > CLEAR_HI / ZQ
    S = np.nonzero(top)[0]; log(f"① 면 점 {len(S):,}")
    # ② 몸통 자리 · ③ 받침
    r = int(round(BODY_R / COL)); offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= r * r]
    SK = np.sort((ck[S] << 24) | zq[S])                           # 면 점만의 정렬 키 (받침 검사용)
    blocked = np.zeros(len(S), bool); support = np.zeros(len(S), np.int32)
    sx, sy, sz = ix[S], iy[S], zq[S]
    lo_b, hi_b, st = int(BODY_LO / ZQ), int(CLEAR_HI / ZQ), int(STEP / ZQ)
    for dx, dy in offs:
        nk = colkey(sx + dx, sy + dy)
        blocked |= any_in_band(K, nk, sz + lo_b, sz + hi_b) > 0
        support += any_in_band(SK, nk, sz - st, sz + st) > 0
    ok = ~blocked & (support >= SUPPORT_FRAC * len(offs))
    S = S[ok]; log(f"② 몸통 자리 · ③ 받침 통과 {len(S):,}")
    # 0.2 m 칸 · 높이 층마다 하나 (칸 안에서 STEP 넘게 떨어진 높이는 다른 층)
    cx = np.floor(P[S, 0] / CELL).astype(np.int64); cy = np.floor(P[S, 1] / CELL).astype(np.int64); cz = zq[S]
    ckey = colkey(cx, cy); o = np.lexsort((-cz, ckey)); S, cx, cy, cz, ckey = S[o], cx[o], cy[o], cz[o], ckey[o]
    newcol = np.r_[True, ckey[1:] != ckey[:-1]]; lvl_start = newcol.copy()
    lvl_start[1:] |= (cz[:-1] - cz[1:]) > st                     # 높은 것부터: 위 점과 STEP 넘게 낮으면 새 층
    keep = np.nonzero(lvl_start)[0]                               # 층의 맨 위 점
    S, cx, cy, cz, ckey = S[keep], cx[keep], cy[keep], cz[keep], ckey[keep]
    W = P[S]; log(f"0.2 m 칸 대표 점 {len(W):,}")
    # ④ 이어짐: 이웃 칸(8방향) 층끼리 높이 차 STEP 안이면 연결
    CK = (ckey << 24) | cz; oo = np.argsort(CK); CKs = CK[oo]
    rows, cols = [], []
    for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        nk = colkey(cx + dx, cy + dy)
        a = np.searchsorted(CKs, (nk << 24) | (cz - st), "left"); b = np.searchsorted(CKs, (nk << 24) | (cz + st), "right")
        m = b > a
        for k in range(3):                                        # 이웃 칸 층은 보통 1 개 — 앞 3 개까지
            mm = m & (a + k < b); i = np.nonzero(mm)[0]
            rows.append(i); cols.append(oo[a[i] + k])
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    G = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(W), len(W)))
    ncomp, lab = connected_components(G, directed=False)
    # 매핑 경로가 밟은 칸 → 그 덩어리만
    kf = os.path.join(root, "graph", "keyframes_tum.txt"); seeds = set()
    if os.path.exists(kf):
        T = read_tum_xyz(kf)
        seg = [T[:1]] + [np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b - a) / 0.5))))[1:] for a, b in zip(T[:-1], T[1:])]
        T = np.concatenate(seg)
        rs = int(np.ceil(SEED_R / CELL))
        tx = np.floor(T[:, 0] / CELL).astype(np.int64); ty = np.floor(T[:, 1] / CELL).astype(np.int64)
        tz_lo = ((T[:, 2] - SEED_DZ[1] - z0) / ZQ).astype(np.int64); tz_hi = ((T[:, 2] - SEED_DZ[0] - z0) / ZQ).astype(np.int64)
        for dx in range(-rs, rs + 1):
            for dy in range(-rs, rs + 1):
                nk = colkey(tx + dx, ty + dy)
                a = np.searchsorted(CKs, (nk << 24) | tz_lo, "left"); b = np.searchsorted(CKs, (nk << 24) | tz_hi, "right")
                for i in np.nonzero(b > a)[0]: seeds.add(int(lab[oo[a[i]]]))
        reach = np.isin(lab, list(seeds))
    else:
        log("키프레임 궤적 없음 → 이어짐 검사 생략 (모든 덩어리)"); reach = np.ones(len(W), bool)
    log(f"④ 경로와 이어진 덩어리 {len(seeds)} / {ncomp} → 점 {int(reach.sum()):,}")
    W = W[reach]; Sx = S[reach]
    # ⑤ 의미 라벨: 메인 맵 점과 같은 좌표(1 mm)로 찾아서 장애물 클래스 제외
    cls = np.full(len(W), 255, np.uint8); names = []
    semp = os.path.join(comp, "main_map", "main_map_semantic.npz")
    if os.path.exists(semp):
        d = np.load(semp, allow_pickle=True); X = d["xyz"]; L = d["label"]; names = [str(c) for c in d["classes"]]
        cd = json.loads(str(d["classdict"])) if "classdict" in d.files else {}
        q = lambda A: ((np.round(A[:, 0] * 1000).astype(np.int64) + (1 << 20)) << 42) | ((np.round(A[:, 1] * 1000).astype(np.int64) + (1 << 20)) << 21) | (np.round(A[:, 2] * 1000).astype(np.int64) + (1 << 20))
        XK = q(X); oX = np.argsort(XK); XK = XK[oX]; WK = q(W)
        j = np.clip(np.searchsorted(XK, WK), 0, len(XK) - 1); hit = XK[j] == WK
        cls[hit] = L[oX[j[hit]]]
        roles = {i: c.get("role") for i, c in enumerate(cd.get("classes", []))}
        bad = np.array([roles.get(int(c)) in ("obstacle", "dynamic") for c in range(256)])
        drop = bad[cls]; log(f"⑤ 의미 라벨 일치 {int(hit.mean() * 100)} %, 장애물 라벨 제외 {int(drop.sum()):,}")
        W, cls = W[~drop], cls[~drop]
    out = os.path.join(comp, "potree"); os.makedirs(out, exist_ok=True)
    rec = np.zeros(len(W), np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("c", "u1")])); rec["x"], rec["y"], rec["z"] = W.T; rec["c"] = cls
    rec.tofile(os.path.join(out, "walkable.bin"))
    meta = {"format": "walkable v1: float32 x y z + uint8 class (13 B, little endian)", "points": int(len(W)), "cell_m": CELL, "classes": names,
            "source": os.path.relpath(src, root), "rule": {"clearance": [CLEAR_LO, CLEAR_HI], "body_r": BODY_R, "body_lo": BODY_LO, "step": STEP,
            "support_frac": SUPPORT_FRAC, "connected_to_mapping_path": True, "drop_roles": ["obstacle", "dynamic"]},
            "note": "로봇 nav3d 그래프를 흉내 낸 근사 (scripts/package/walkable_surface.py)", "built": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(out, "walkable.json"), "w"), ensure_ascii=False, indent=1)
    log(f"walkable.bin: {len(W):,} 점, {len(W) * 13 / 1e6:.1f} MB ({time.time() - t0:.0f} s)")
    return meta


_cache = {}


def off_surface(root, P, tol=0.03):
    """P (N,3) 중 갈 수 있는 면 점(walkable.bin)에서 tol m 넘게 떨어진 것의 번호. walkable.bin 이 없으면 None (검사 못 함)."""
    f = os.path.join(root, "compiled", "potree", "walkable.bin")
    if not os.path.exists(f): return None
    key = (f, os.path.getmtime(f))
    if _cache.get("key") != key:
        W = np.fromfile(f, np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("c", "u1")]))
        xyz = np.stack([W["x"], W["y"], W["z"]], 1).astype(np.float64); o = np.argsort(xyz[:, 0], kind="stable")
        _cache.update(key=key, xyz=xyz[o])                   # x 로 정렬 → 점마다 x±tol 창만 본다 (scipy 없는 포털 venv 에서도)
    xyz = _cache["xyz"]; Q = np.asarray(P, np.float64).reshape(-1, 3); bad = []
    for i, q in enumerate(Q):
        lo, hi = np.searchsorted(xyz[:, 0], q[0] - tol, side="left"), np.searchsorted(xyz[:, 0], q[0] + tol, side="right")
        if hi <= lo or np.min(np.sum((xyz[lo:hi] - q) ** 2, 1)) > tol * tol: bad.append(i)
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    a = sys.argv[1]; build(a if os.path.isabs(a) else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output", a))
