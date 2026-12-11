#!/usr/bin/env python3
"""Map Portal — 빌드된 Map Package 들을 한 페이지에서 보고 관리하는 로컬 웹 서버 (9092).
- /                         포털 페이지 (세션 카드: 데이터셋·로그·통계·rerun 링크·영상 자동재생·빌드 로그)
- /api/maps                 output/*/compiled/map_manifest.json 스캔 → JSON
- /api/log/<name>           빌드 로그 tail
- /api/maps/<name>/waypoints  Potree 뷰어에서 찍은 웨이포인트 (GET 목록 · POST {label, points} 저장 · POST …/waypoints/<label>/delete)
- /api/maps/<name>/missions   경로별 미션 BT 모델 (GET 목록 · POST {label, behaviors, modes, speeds, laps, record} 저장 · preview: true 면 XML 만 · POST …/missions/<label>/delete) → 로봇 패키지 missions/<label>.xml
- /api/maps/<name>/fill       보행 맵 '메울까요?' 후보 + 사용자 결정 (GET · POST {decisions: {id: fill|skip}} → compiled/locomotion/user_fill.json, 다음 로봇 패키지에 반영)
- /api/maps/<name>/erase      보행 맵 '지우기' 상자 (GET 저장된 상자+상자별 지울 셀 수 · POST {boxes: [{id, c, s, yaw, note}]} → compiled/locomotion/user_erase.json,
                              빈 목록이면 파일 삭제 · POST {boxes, preview: true} 저장 없이 셀 수만). 다음 로봇 패키지에만 반영 (원본 타일 그대로)
- 그 외 경로                저장소 파일 서빙 (CORS) — rerun 뷰어가 .rrd 를 여기서 받는다 (rrd_http.py 대체)
사용: python tools/map_portal.py [저장소 루트=이 파일의 상위] [포트=9092]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "scripts")))  # 코드 루트 scripts/ (common · package import; 리팩터링 4단계 이후)
import http.server, functools, glob, json, os, re, subprocess, sys, threading, time, urllib.parse

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 9092
OUT = os.path.join(ROOT, "output"); SESS = os.path.join(ROOT, "sessions")
DATASET_ROOTS = [p for p in os.environ.get("DATASET_ROOTS", "/data3/mcap-logging-data:/data2").split(":") if p]
CONTAINER = os.environ.get("BUILD_CONTAINER", "offline_3d_semantic_map")
TOKEN = os.environ.get("PORTAL_TOKEN", "")            # 설정되면 빌드/취소 POST 에 X-Portal-Token 헤더 필요
JOBS_FILE = os.path.join(SESS, "jobs.json")
STEPS = "Q,A,S,M,R,B,C,D,E,N,L,G,H,V".split(",")   # 2026-11-24: M 메인 맵 · L 보행 맵 (옛 F 는 L 로 넘어감)
OPTION_SPEC = {   # 웹 폼에서 받는 옵션: (타입, 기본값, 범위)
    "lidar_fusion": ("bool", True, None), "mask_bottom_px": ("int", 60, (0, 200)), "drop_classes": ("str", "person", None),
    "vlm_edges": ("bool", True, None), "vlm_max_pairs": ("int", 30, (0, 200)),
    "occupancy_res": ("float", 0.2, (0.1, 0.5)), "prob_hit": ("float", 0.85, (0.5, 0.99)), "prob_miss": ("float", 0.45, (0.05, 0.5)),
    "h_ground": ("int", 2, (1, 10)), "h_obs": ("int", 3, (1, 10)), "clearance": ("float", 1.4, (0.5, 3.0)), "band_min": ("float", 0.3, (0.1, 1.0)),
    "view_cubes": ("bool", False, None), "view_coarse": ("float", 0.3, (0.1, 1.0)), "video_speed": ("int", 15, (0, 60)), "video_pipeline": ("bool", True, None),
    "classdict": ("str", "default", None), "label_edge_px": ("int", 4, (0, 12)), "require_depth": ("str", "true", None),
    "geometry": ("str", "keyframe_scans", None),   # keyframe_scans(기본, 트랙 2) | all_scans | pcd(로봇 저장 지도 그대로) | raw_scans(기존 트랙 1)
    "pose_graph": ("bool", False, None), "lidar_extrinsic": ("str", "calib", None), "livox_flip": ("bool", True, None),
    "depth_fill_range": ("float", 4.0, (0.0, 10.0)), "depth_fill_gap": ("float", 0.15, (0.05, 0.5)),
    "voxel3d": ("bool", True, None)}   # 보행용 3D 확률 복셀 사전맵(build_voxel3d.py) 생성 여부
GEOMETRIES = ("keyframe_scans", "all_scans", "pcd", "raw_scans")
def find_robot_map(dp):
    """데이터셋 폴더 안 로봇 저장 지도 (map_*/ 또는 하위 폴더의 <name>.pcd + <name>.txt 짝) → {"pcd","traj","name"} 또는 None"""
    cands = []
    for sub in [dp] + [os.path.join(dp, d) for d in sorted(os.listdir(dp)) if os.path.isdir(os.path.join(dp, d)) and d not in ("raisin_config",)]:
        for f in os.listdir(sub):
            if f.endswith(".pcd") and not f.endswith("_gt.pcd") and os.path.exists(os.path.join(sub, f[:-4] + ".txt")): cands.append(os.path.join(sub, f))
    if not cands:                                             # 지도 폴더가 데이터셋 옆(형제 폴더)에 있는 경우 (예: /data3/mcap-logging-data/20260915/260915_test)
        par = os.path.dirname(dp)
        for d in sorted(os.listdir(par)) if os.path.isdir(par) else []:
            sub = os.path.join(par, d)
            if sub == dp or not os.path.isdir(sub) or any(re.fullmatch(r"log_\d{3}\.mcap", f) for f in os.listdir(sub)): continue
            for f in os.listdir(sub):
                if f.endswith(".pcd") and not f.endswith("_gt.pcd") and os.path.exists(os.path.join(sub, f[:-4] + ".txt")): cands.append(os.path.join(sub, f))
    if not cands: return None
    p = sorted(cands, key=os.path.getmtime)[-1]; return {"pcd": p, "traj": p[:-4] + ".txt", "name": os.path.basename(p)[:-4], "sibling": os.path.dirname(p).startswith(dp) is False}
HTML = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "map_portal.html"), encoding="utf-8").read()
_pub = {"t": 0.0, "v": ""}
def public_url():
    """외부 접속 주소: PORTAL_PUBLIC_URL 환경변수, 없으면 cloudflared quick tunnel 로그에서 최신 주소 (프로세스가 살아 있을 때만)."""
    if os.environ.get("PORTAL_PUBLIC_URL"): return os.environ["PORTAL_PUBLIC_URL"]
    if time.time() - _pub["t"] < 30: return _pub["v"]
    url = ""
    try:
        alive = subprocess.run(["pgrep", "-f", f"cloudflared tunnel .*{PORT}"], capture_output=True).returncode == 0
        log = os.environ.get("PORTAL_TUNNEL_LOG", f"/tmp/cf_quick_{PORT}.log")
        if alive and os.path.exists(log):
            m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", open(log, errors="replace").read())
            if m: url = m[-1]
    except Exception: pass
    _pub.update(t=time.time(), v=url); return url
sys.path.insert(0, os.path.join(ROOT, "scripts")); from common import classdict as CD
LABELS = {space: CD.labels_for(space) for space in {m["labels"] for m in CD.MODELS.values()}}   # 라벨 공간별 목록 (편집기 검색용): classdicts/<space>_labels.json
ADE_LABELS = LABELS.get("ade20k", [])

_ds_cache = {"t": 0, "v": []}
def scan_datasets():
    """DATASET_ROOTS 아래(깊이 ≤4)에서 log_*.mcap 이 있는 폴더 = 데이터셋"""
    if time.time() - _ds_cache["t"] < 60: return _ds_cache["v"]
    out = []
    for root in DATASET_ROOTS:
        if not os.path.isdir(root): continue
        base_depth = root.rstrip("/").count("/")
        for dp, dn, fn in os.walk(root):
            if dp.count("/") - base_depth >= 4 or os.path.basename(dp).startswith(("_", ".")) or "/output/" in dp + "/" or dp.startswith(OUT):
                dn[:] = []; continue
            logs = sorted(f for f in fn if re.fullmatch(r"log_\d{3}\.mcap", f))
            if not logs: continue
            sizes = [os.path.getsize(os.path.join(dp, f)) for f in logs]; nums = [int(f[4:7]) for f in logs]
            mt = max(os.path.getmtime(os.path.join(dp, f)) for f in logs)
            out.append({"path": dp, "name": os.path.basename(dp), "parent": os.path.basename(os.path.dirname(dp)), "n_logs": len(logs), "log_min": nums[0], "log_max": nums[-1],
                        "contiguous": nums == list(range(nums[0], nums[-1] + 1)), "size_gb": round(sum(sizes) / 1e9, 2), "recorded": time.strftime("%Y-%m-%d %H:%M", time.localtime(mt)),
                        "has_calib": os.path.isdir(os.path.join(dp, "raisin_config", "calibration")), "robot_map": find_robot_map(dp)})
            dn[:] = []
    out.sort(key=lambda d: d["recorded"], reverse=True); _ds_cache.update(t=time.time(), v=out); return out

class Jobs:
    """빌드 작업 큐: 한 번에 하나만 (GPU 공유). jobs.json 에 영속."""
    def __init__(self):
        self.lock = threading.Lock(); self.jobs = []; self.load()
        threading.Thread(target=self.worker, daemon=True).start()
    def load(self):
        try: self.jobs = json.load(open(JOBS_FILE))
        except Exception: self.jobs = []
        for j in self.jobs:            # 포털 재시작으로 추적을 잃은 작업 정리
            if j["status"] in ("running", "queued"): j["status"] = "unknown"; j["note"] = "포털 재시작으로 추적 끊김 — 로그 확인"
        self.save()
    def save(self):
        os.makedirs(SESS, exist_ok=True); json.dump(self.jobs, open(JOBS_FILE, "w"), ensure_ascii=False, indent=1)
    def add(self, name, yaml_path, spec):
        with self.lock:
            if any(j["name"] == name and j["status"] in ("queued", "running") for j in self.jobs): raise ValueError("같은 이름의 작업이 이미 진행 중")
            self.jobs.append({"name": name, "yaml": yaml_path, "spec": spec, "status": "queued", "queued_at": time.time(), "started_at": None, "ended_at": None, "rc": None, "pid": None}); self.save()
    def cancel(self, name):
        with self.lock:
            for j in self.jobs:
                if j["name"] == name and j["status"] == "queued": j["status"] = "cancelled"; j["ended_at"] = time.time(); self.save(); return True
                if j["name"] == name and j["status"] == "running" and j.get("pid"):
                    subprocess.run(["docker", "exec", CONTAINER, "pkill", "-f", f"build_map_package.py session_{name}.yaml"]); j["status"] = "cancelled"; j["ended_at"] = time.time(); self.save(); return True
        return False
    def worker(self):
        while True:
            job = None
            with self.lock:
                if not any(j["status"] == "running" for j in self.jobs):
                    job = next((j for j in self.jobs if j["status"] == "queued"), None)
                    if job: job["status"] = "running"; job["started_at"] = time.time(); self.save()
            if not job: time.sleep(2); continue
            log = os.path.join(SESS, f"{job['name']}_build.out")
            cmd = ["docker", "exec", CONTAINER, "bash", "-lc", f"cd {SESS} && python ../scripts/build_map_package.py {os.path.basename(job['yaml'])}"]
            with open(log, "a") as lf:
                lf.write(f"===== WEB BUILD {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"); lf.flush()
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                with self.lock: job["pid"] = p.pid; self.save()
                rc = p.wait()
            with self.lock:
                if job["status"] == "running": job["status"] = "done" if rc == 0 else "failed"
                job["rc"] = rc; job["ended_at"] = time.time(); self.save()
    def view(self):
        out = []
        for j in self.jobs[::-1]:
            v = dict(j); log = os.path.join(SESS, f"{j['name']}_build.out"); step = None
            if os.path.exists(log):
                try:
                    txt = open(log, errors="replace").read()[-20000:]
                    m = re.findall(r"===== 단계 (\w) =====", txt); step = m[-1] if m else None
                except Exception: pass
            v["step"] = step; v["step_index"] = STEPS.index(step) + 1 if step in STEPS else 0; v["n_steps"] = len(STEPS)
            v["elapsed_s"] = round((v["ended_at"] or time.time()) - v["started_at"]) if v.get("started_at") else 0
            v["map_ready"] = os.path.exists(os.path.join(OUT, j["name"], "compiled", "map_manifest.json"))
            out.append(v)
        return out
JOBS = None

def make_yaml(spec):
    """웹 폼 → session_<name>.yaml (검증 포함). 반환: (yaml_path, 정규화된 spec)"""
    name = str(spec.get("name", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,48}", name): raise ValueError("이름은 영문/숫자/_/- 2~49자")
    ds = next((d for d in scan_datasets() if d["path"] == spec.get("dataset")), None)
    if not ds: raise ValueError("데이터셋을 찾을 수 없음")
    a, b = int(spec.get("log_from", ds["log_min"])), int(spec.get("log_to", ds["log_max"]))
    if not (ds["log_min"] <= a <= b <= ds["log_max"]): raise ValueError("로그 범위가 데이터셋을 벗어남")
    if os.path.exists(os.path.join(OUT, name, "compiled", "map_manifest.json")) and not spec.get("overwrite"): raise ValueError("같은 이름의 맵이 이미 있음 (다른 이름을 쓰거나 덮어쓰기 선택)")
    opts = {}
    for k, (typ, dflt, rng) in OPTION_SPEC.items():
        v = spec.get("options", {}).get(k, dflt)
        try:
            v = {"bool": lambda x: bool(x) if not isinstance(x, str) else x.lower() in ("1", "true", "on", "yes"), "int": int, "float": float, "str": str}[typ](v)
        except Exception: raise ValueError(f"옵션 {k} 값이 잘못됨")
        if rng and not (rng[0] <= v <= rng[1]): raise ValueError(f"옵션 {k} 는 {rng[0]}~{rng[1]} 범위")
        opts[k] = v
    y = {"root": name, "mcap_dir": ds["path"], "logs": list(range(a, b + 1)),
         "options": {"map_id": spec.get("map_id") or name, "lidar_fusion": opts["lidar_fusion"], "mask_bottom_px": opts["mask_bottom_px"], "drop_classes": opts["drop_classes"],
                     "vlm_edges": opts["vlm_edges"], "vlm_max_pairs": opts["vlm_max_pairs"], "occupancy_res": opts["occupancy_res"], "prob_hit": opts["prob_hit"], "prob_miss": opts["prob_miss"],
                     "costmap": {"h_ground": opts["h_ground"], "h_obs": opts["h_obs"], "clearance": opts["clearance"], "band_min": opts["band_min"]},
                     "view_cubes": opts["view_cubes"], "view_coarse": opts["view_coarse"], "video_speed": opts["video_speed"], "video_pipeline": opts["video_pipeline"],
                     "classdict": opts["classdict"], "label_edge_px": opts["label_edge_px"], "require_depth": opts["require_depth"], "pose_graph": opts["pose_graph"]}}
    if opts["classdict"] != "default" and not os.path.exists(os.path.join(CD.DIR, f"{opts['classdict']}.json")): raise ValueError(f"클래스 사전 '{opts['classdict']}' 없음")
    if opts["geometry"] not in GEOMETRIES: raise ValueError(f"geometry 는 {GEOMETRIES} 중 하나")
    if opts["lidar_extrinsic"] not in ("calib", "slam"): raise ValueError("lidar_extrinsic 은 calib | slam")
    if str(opts["require_depth"]).lower() not in ("true", "false", "lidar"): raise ValueError("require_depth 는 true | false | lidar")
    y["options"].update({"lidar_extrinsic": opts["lidar_extrinsic"], "livox_flip": opts["livox_flip"], "depth_fill_range": opts["depth_fill_range"], "depth_fill_gap": opts["depth_fill_gap"]})
    if opts["geometry"] != "raw_scans":                          # 트랙 2: 로봇 저장 지도(.pcd/.txt) 필요
        rm = ds.get("robot_map")
        if not rm: raise ValueError("이 데이터셋에 로봇 저장 지도(<name>.pcd + <name>.txt, 보통 map_*/ 폴더)가 없음 — geometry=raw_scans(기존 방식) 로 빌드하거나 지도 폴더를 넣어 주세요")
        y["options"]["robot_map"] = {"pcd": rm["pcd"], "traj": rm["traj"], "geometry": opts["geometry"]}; y["options"]["pose_graph"] = True
    import yaml as _y
    path = os.path.join(SESS, f"session_{name}.yaml"); os.makedirs(SESS, exist_ok=True)
    open(path, "w", encoding="utf-8").write(f"# 웹 콘솔에서 생성 {time.strftime('%Y-%m-%d %H:%M')} · 데이터셋 {ds['name']}\n" + _y.safe_dump(y, allow_unicode=True, sort_keys=False))
    return path, {"name": name, "dataset": ds["path"], "dataset_name": ds["name"], "logs": [a, b], "options": y["options"]}

def scan_maps():
    maps = []
    if not os.path.isdir(OUT): return maps
    for name in sorted(os.listdir(OUT)):
        comp = os.path.join(OUT, name, "compiled"); man_p = os.path.join(comp, "map_manifest.json")
        if not os.path.exists(man_p): continue
        try: man = json.load(open(man_p))
        except Exception: continue
        summ = {}
        sp = os.path.join(comp, "summary.json")
        if os.path.exists(sp):
            try: summ = json.load(open(sp))
            except Exception: pass
        rel = lambda f: (f"output/{name}/compiled/{f}" if f and os.path.isfile(os.path.join(comp, f)) else None)   # f="" 면 compiled 디렉터리가 잡혀 빈 <video> 가 뜨던 버그
        vids = sorted(f for f in os.listdir(comp) if f.endswith(".mp4"))
        logs = man.get("source", {}).get("logs", [])
        size = sum(v.get("dir_bytes", v.get("bytes", 0)) for v in man.get("files", {}).values())
        build_out = os.path.join(ROOT, "sessions", f"{name}_build.out")
        qual = {}
        qp = os.path.join(comp, "data_quality.json")
        if os.path.exists(qp):
            try:
                q = json.load(open(qp)); tp = q.get("topics", {})
                qual = {"duration_s": q.get("duration_s"), "n_gaps": len(q.get("gaps", [])), "missing_total": sum(v.get("missing_est", 0) for v in tp.values()),
                        "topics": {k: {"count": v["count"], "expected": v["expected"], "missing_est": v["missing_est"], "rate_hz": v["rate_hz"], "dt_max_ms": v["dt_max_ms"], "bytes_mb": v["bytes_mb"], "n_gaps": v["n_gaps"],
                                       "late_start": [c["log"] for c in v.get("coverage", []) if (c.get("start_delay_s") or 0) > 1.0]} for k, v in tp.items()},
                        "log_gaps_s": q.get("log_gaps_s", [])}
            except Exception: pass
        tags = {}; edges_sample = []; classes = {}
        try:
            for o in json.load(open(os.path.join(comp, "session_objects.json"))):
                t = o.get("tag") or "?"; tags[t] = tags.get(t, 0) + 1
        except Exception: pass
        for fn, src in (("session_edges_vlm.json", "vlm"), ("voxel_session_relations.json", "terrain"), ("session_edges.json", "heuristic")):
            try:
                for e in json.load(open(os.path.join(comp, fn))):
                    if src == "vlm": d = f"{e['object_1']['tag']} {e['relation']} {e['object_2']['tag']}"; c = e.get("confidence")
                    elif src == "terrain": d = f"{e.get('tag','?')} on {e.get('on','?')}"; c = None
                    else: d = e.get("edge_description", ""); c = None
                    edges_sample.append({"src": src, "desc": d, "conf": c})
            except Exception: pass
        edges_sample = edges_sample[:40]
        if os.path.exists(qp):
            try: qual["log_bounds"] = json.load(open(qp)).get("log_bounds", [])
            except Exception: pass
        graph = None; gp = os.path.join(OUT, name, "graph", "graph.json")
        if os.path.exists(gp):
            try:
                import numpy as _np
                g = json.load(open(gp)); To = _np.array([n["T_odom"] for n in g["nodes"]])[:, :3, 3]; Tc = _np.array([n["T_corr"] for n in g["nodes"]])[:, :3, 3]
                sh = _np.linalg.norm(Tc - To, axis=1); ev = os.path.join(OUT, name, "graph", "eval_heldout.json")
                graph = {"source": g.get("source"), "keyframes": len(g["nodes"]), "loops": g.get("loops", 0), "shift_mean_m": round(float(sh.mean()), 3), "shift_max_m": round(float(sh.max()), 3),
                         "rrd": f"output/{name}/graph/graph_view.rrd" if os.path.exists(os.path.join(OUT, name, "graph", "graph_view.rrd")) else None,
                         "eval": json.load(open(ev)) if os.path.exists(ev) else None, "eval_rrd": f"output/{name}/graph/eval.rrd" if os.path.exists(os.path.join(OUT, name, "graph", "eval.rrd")) else None}
            except Exception as ex: graph = {"error": str(ex)}
        maps.append({"name": name, "quality": qual, "graph": graph, "quality_rrd": rel("data_quality.rrd"), "bev": rel("bev.png"), "tags": dict(sorted(tags.items(), key=lambda kv: -kv[1])), "edges_sample": edges_sample, "map_id": man.get("map_id", name), "built": man.get("built", ""), "frame": man.get("frame", ""),
                     "mcap_dir": man.get("source", {}).get("mcap_dir", ""), "logs": logs, "n_logs": len(logs), "calib": man.get("source", {}).get("calib", ""),
                     "options": man.get("options", {}), "files": man.get("files", {}), "package_mb": round(size / 1e6, 1), "geometry_source": man.get("geometry_source", "raw scans"),
                     "summary": summ, "rrd": rel("map_package.rrd"), "manifest": f"output/{name}/compiled/map_manifest.json",
                     "voxel3d": man.get("voxel3d"), "voxel3d_rrd": rel("voxel3d_view.rrd"), "potree": (f"output/{name}/compiled/potree/index.html" if os.path.exists(os.path.join(comp, "potree", "index.html")) else None),   # tools/potree/potree_export.py
                     "voxel3d_variants": sorted({os.path.basename(f)[len("session_voxel3d_"):-len(".npz")] for f in glob.glob(os.path.join(comp, "session_voxel3d_*.npz")) if not os.path.basename(f).startswith("eval_") and not f.endswith("_summary.npz")}),   # 예: ["iso025"]
                     "voxel3d_tile_variants": sorted({os.path.basename(os.path.dirname(f))[len("session_voxel3d_"):-len("_tiles")] for f in glob.glob(os.path.join(comp, "session_voxel3d_*_tiles", "index.json")) if not os.path.exists(os.path.dirname(f)[:-len("_tiles")] + ".npz")}),   # npz 없이 타일만 (예: ["stair"] = 계단 디딤판 채움)
                     "nav3d": ({"check_png": rel("nav3d/nav3d_graph_check.png"), "summary": rel("nav3d/nav3d_graph_summary.json")} if os.path.exists(os.path.join(comp, "nav3d", "nav3d_graph_summary.json")) else None),   # 빌드 N 단계
                     # 2026-11-24 구조: ① 메인 맵 compiled/main_map/ ② 보행 맵 compiled/locomotion/ (없으면 옛 빌드)
                     "main_map": ({"pcd": rel("main_map/main_map.pcd"), "semantic_pcd": rel("main_map/main_map_semantic.pcd"), "localization_pcd": rel("main_map/localization_map.pcd")}
                                  if os.path.exists(os.path.join(comp, "main_map", "main_map.pcd")) else None),
                     "locomotion": ({"tiles": rel("locomotion/tiles/index.json"), "stair_png": rel("locomotion/stair_check.png"), "stair_model": rel("locomotion/tiles_stair.json")}
                                    if os.path.exists(os.path.join(comp, "locomotion", "tiles", "index.json")) else None),
                     "maps": man.get("maps"),
                     "voxel3d_stair": ({"model": f"output/{name}/compiled/session_voxel3d_stair_tiles_stair.json", "check_png": rel("voxel3d_stair_check.png")} if os.path.exists(os.path.join(comp, "session_voxel3d_stair_tiles_stair.json")) else None),
                     "voxel3d_variant_rrds": {os.path.basename(f)[len("voxel3d_"):-len("_view.rrd")]: f"output/{name}/compiled/{os.path.basename(f)}" for f in glob.glob(os.path.join(comp, "voxel3d_*_view.rrd"))}, "voxel3d_bev": rel("voxel3d_bev.png"), "voxel3d_tiles": (f"output/{name}/compiled/session_voxel3d_tiles/index.json" if os.path.exists(os.path.join(comp, "session_voxel3d_tiles", "index.json")) else None),
                     "voxel3d_eval": (json.load(open(os.path.join(comp, "voxel3d_eval.json"))) if os.path.exists(os.path.join(comp, "voxel3d_eval.json")) else None),
                     "videos": [f"output/{name}/compiled/{v}" for v in vids], "video_pipeline": rel(next((v for v in vids if "pipeline" in v), "")),
                     "video_rgb": rel(next((v for v in vids if "rgb" in v), "")),
                     "has_log": os.path.exists(build_out), "mtime": os.path.getmtime(man_p)})
    maps.sort(key=lambda m: -m["mtime"])
    return maps

ROBOTS_FILE = os.environ.get("ROBOTS_FILE") or os.path.join(ROOT, "tools", "robots.json"); ROBOTS_EXAMPLE = os.path.join(ROOT, "tools", "robots.example.json")
DEPLOY_SH = os.path.join(ROOT, "tools", "deploy_robot_map.sh")
DEPLOY_ENABLED = os.environ.get("PORTAL_ROBOT_DEPLOY", "0") == "1"      # 1 일 때만 웹에서 로봇에 넣기 (노트북 컨테이너는 container.sh 가 켬). 꺼져 있으면 터미널 명령만 안내
DEPLOYS = {}; _dep_lock = threading.Lock()
def load_robots():
    """tools/robots.json (없으면 robots.example.json) → {"defaults", "robots"}"""
    for f in (ROBOTS_FILE, ROBOTS_EXAMPLE):
        if os.path.exists(f):
            try: return json.load(open(f, encoding="utf-8"))
            except Exception: pass
    return {"defaults": {}, "robots": []}
def robots_public():
    """기본값·로봇 목록 (웹에 보내는 것). 비밀번호는 저장하지 않는 방침이지만 옛 파일에 있으면 뺀다"""
    c = load_robots(); d = {"user": "raion", "ws": "raisin_master", "port": 22, **{k: v for k, v in (c.get("defaults") or {}).items() if k != "password"}}
    return d, [{k: v for k, v in r.items() if k != "password"} for r in c.get("robots") or [] if r.get("name") and r.get("host")]
def save_robot(name, user, host, port, ws):
    """robots.json 에 로봇 추가·갱신 (없으면 예시에서 만든다). 비밀번호는 저장하지 않는다 (매번 입력)."""
    c = load_robots(); c.setdefault("robots", [])
    r = {"name": name, "host": host, **({"user": user} if user else {}), **({"port": port} if port and port != 22 else {}), **({"ws": ws} if ws else {})}
    c["robots"] = [x for x in c["robots"] if x.get("name") != name] + [r]
    tmp = ROBOTS_FILE + ".tmp"; json.dump(c, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2); os.replace(tmp, ROBOTS_FILE)
    if os.getuid() == 0: st = os.stat(ROOT); os.chown(ROBOTS_FILE, st.st_uid, st.st_gid)   # 노트북 컨테이너(root) — 사용자가 직접 고칠 수 있게
def start_deploy(args, key, password):
    """tools/deploy_robot_map.sh 를 백그라운드로 — 출력 줄을 모아 /api/robot_deploy/<id> 로 보여 준다. 비밀번호는 환경변수로만 넘긴다(저장·로그 없음)"""
    with _dep_lock:
        if any(j["key"] == key and not j["done"] for j in DEPLOYS.values()): raise ValueError("같은 로봇에 이미 진행 중인 작업이 있습니다")
        for k in sorted(DEPLOYS, key=lambda k: DEPLOYS[k]["t"])[:-30]: DEPLOYS.pop(k)
        jid = f"{int(time.time() * 1000):x}"; job = {"id": jid, "key": key, "lines": [], "done": False, "rc": None, "t": time.time()}; DEPLOYS[jid] = job
    p = subprocess.Popen(["bash", DEPLOY_SH, *args], cwd=ROOT, env={**os.environ, "ROBOT_SSH_PASS": password}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1)
    def pump():
        for line in p.stdout: job["lines"].append(line.rstrip("\n"))
        job.update(rc=p.wait(), done=True)
    threading.Thread(target=pump, daemon=True).start(); return jid

def refresh_package_paths(root, log):
    """사용자 웨이포인트를 바꾼 뒤, 이미 만들어 둔 로봇 패키지 폴더(compiled/export/robot/<이름>/)의 paths/ 도 맞춘다.
    (포털 'Deploy to robot' 은 패키지를 새로 만들어서 어차피 들어가지만, 터미널에서 tools/deploy_robot_map.sh <폴더> 로 바로 보낼 때를 위해)
    zip 은 다시 만들지 않는다 — 폴더를 보내거나 패키지를 다시 만들 것."""
    from package import auto_waypoints as AW
    done = []
    for d in sorted(glob.glob(os.path.join(root, "compiled", "export", "robot", "*", ""))):
        d = d.rstrip(os.sep); name = os.path.basename(d); mi = os.path.join(d, "map_info.json")
        if name.startswith(".") or not os.path.isfile(os.path.join(d, name + ".pcd")) or not os.path.isfile(mi): continue
        info = json.load(open(mi))
        for u in info.get("user_waypoints") or []:            # 예전에 넣은 사용자 경로 파일을 지우고 다시 쓴다 (지운 경로도 반영)
            for f in u.get("files") or []:
                fp = os.path.realpath(os.path.join(d, f))
                if fp.startswith(os.path.join(os.path.realpath(d), "paths") + os.sep) and os.path.isfile(fp): os.remove(fp)
        info["user_waypoints"] = AW.write_user_paths(d, name, root, log)
        info["missions"] = refresh_package_missions(d, name, root, info.get("missions"), log)
        tmp = mi + ".tmp"; json.dump(info, open(tmp, "w"), ensure_ascii=False, indent=1); os.replace(tmp, mi)
        if os.getuid() == 0:
            st = os.stat(ROOT)
            for base, _, files in os.walk(os.path.join(d, "paths")):
                for f in files: os.chown(os.path.join(base, f), st.st_uid, st.st_gid)
            os.chown(mi, st.st_uid, st.st_gid)
        done.append(os.path.relpath(d, ROOT))
    return done
def refresh_package_missions(d, name, root, old, log):
    """패키지 폴더 d 의 missions/*.xml 을 세션의 미션 모델로 다시 쓴다 (예전에 넣은 것은 지우고 — 지운 미션도 반영)."""
    from package import auto_waypoints as AW, mission_bt as MB
    md = os.path.join(d, "missions")
    for m in old or []:
        fp = os.path.realpath(os.path.join(d, m.get("file", "")))
        if fp.startswith(os.path.realpath(md) + os.sep) and os.path.isfile(fp): os.remove(fp)
    res = MB.write_missions(md, name, root, AW.load_user_paths(root), log)
    if os.getuid() == 0 and os.path.isdir(md):
        st = os.stat(ROOT); os.chown(md, st.st_uid, st.st_gid)
        for f in os.listdir(md): os.chown(os.path.join(md, f), st.st_uid, st.st_gid)
    return res
def missions_reply(root, extra=None):
    """Potree 미션 패널: 저장된 경로마다 미션 모델(경로가 바뀌었으면 좌표로 다시 맞춘 것) + 고를 수 있는 값 + XML 에 들어갈 파라미터."""
    from package import auto_waypoints as AW, mission_bt as MB
    pk = [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(os.path.join(root, "compiled", "export", "robot", "*", "map_info.json")), key=os.path.getmtime)]
    paths = AW.load_user_paths(root)
    return {"missions": MB.load_models(root, paths), "paths": paths,
            "catalog": {k: {"has_param": v[0], "default": v[1], "drives": v[2]} for k, v in MB.CATALOG.items()},
            "modes": list(MB.MODES), "speeds": list(MB.SPEEDS), "params": MB.load_params(root), "packages": pk, **(extra or {})}
def user_paths_reply(root, extra=None):
    from package import auto_waypoints as AW
    pk = [os.path.relpath(os.path.dirname(p), ROOT) for p in sorted(glob.glob(os.path.join(root, "compiled", "export", "robot", "*", "map_info.json")))]
    return {"paths": AW.load_user_paths(root), "packages": pk, "max_points": AW.MAX_SERVICE_WAYPOINTS, **(extra or {})}

def _fill_mod():
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "locomotion_map")
    if d not in sys.path: sys.path.insert(0, d)
    import voxel3d_user_fill as UF; return UF

def fill_reply(root):
    """후보 목록(fill_candidates.json) + 저장된 결정 + 지금 타일과 맞는지."""
    UF = _fill_mod(); comp = os.path.join(root, "compiled"); S, U = UF.load(comp); tiles = os.path.join(comp, "locomotion", "tiles")
    now = UF.tiles_sig(tiles) if os.path.exists(os.path.join(tiles, "index.json")) else None; cs = UF.cand_sig(comp)
    return {"candidates": (S or {}).get("candidates", []), "made": (S or {}).get("made"), "tiles_sig": (S or {}).get("tiles_sig"), "tiles_sig_now": now,
            "stale": bool(S) and S.get("tiles_sig") != now, "decisions": (U or {}).get("decisions", {}), "saved": (U or {}).get("saved"),
            "cand_sig": cs, "decisions_stale": bool(U) and (U.get("tiles_sig") != now or U.get("cand_sig") != cs),
            "preview": os.path.exists(os.path.join(comp, "locomotion", "fill_candidates.bin"))}

def save_fill(root, decisions, seen_cand_sig=None):
    UF = _fill_mod(); comp = os.path.join(root, "compiled"); S, _ = UF.load(comp)
    if not S: raise ValueError("후보 파일이 없습니다 (scripts/locomotion_map/voxel3d_fill_candidates.py 로 먼저 찾기)")
    now = UF.tiles_sig(os.path.join(comp, "locomotion", "tiles"))
    if S.get("tiles_sig") != now: raise ValueError("후보를 찾은 뒤 보행 맵이 바뀜 — 후보를 다시 찾으세요")
    cs = UF.cand_sig(comp)
    if seen_cand_sig != cs: raise ValueError("페이지를 연 뒤 후보를 다시 찾음 (번호가 바뀜) — 페이지를 새로고침하고 다시 고르세요")
    if not isinstance(decisions, dict): raise ValueError("decisions")
    ids = {str(q["id"]) for q in S["candidates"]}; out = {}
    for k, v in decisions.items():
        if str(k) not in ids: raise ValueError(f"없는 후보 {k}")
        if v not in ("fill", "skip"): raise ValueError(f"후보 {k}: fill 또는 skip")
        out[str(k)] = v
    f = os.path.join(comp, "locomotion", "user_fill.json"); tmp = f + ".tmp"
    json.dump({"tiles_sig": now, "cand_sig": cs, "decisions": out, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
               "fill": sum(v == "fill" for v in out.values()), "skip": sum(v == "skip" for v in out.values())}, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, f); return f

def _erase_mod():
    _fill_mod()
    import voxel3d_user_erase as UE; return UE

def erase_counts(tiles, boxes):
    """상자별 지울 셀 수·높이 범위 + 출처별 합 (지금 보행 맵 타일 기준, numpy 만). 타일이 없으면 None."""
    if not os.path.exists(os.path.join(tiles, "index.json")): return None
    UE = _erase_mod(); np = UE.np
    if not boxes: return {"per_box": {}, "per_box_z": {}, "by_src": {}, "total": 0}
    idx, R, X = UE.read_tiles(tiles); h = UE.inside(X, boxes); names = idx.get("source_codes") or {}
    per, pz = {}, {}
    for b in boxes:
        m = h == b["id"]; per[str(b["id"])] = int(m.sum())
        pz[str(b["id"])] = [round(float(X[m, 2].min() - idx["res_z"] / 2), 3), round(float(X[m, 2].max() + idx["res_z"] / 2), 3)] if m.any() else None
    src = {names.get(str(int(k)), f"src {int(k)}").split("(")[0].strip(): int(n) for k, n in zip(*np.unique(R["src"][h > 0], return_counts=True))} if (h > 0).any() else {}
    return {"per_box": per, "per_box_z": pz, "by_src": src, "total": int((h > 0).sum())}

def erase_reply(root, boxes=None, preview=False):
    """저장된 지우기 상자(또는 preview 로 받은 상자) + 지금 타일에서 상자별 지울 셀 수."""
    UE = _erase_mod(); comp = os.path.join(root, "compiled"); U = UE.load(comp); tiles = os.path.join(comp, "locomotion", "tiles")
    now = UE.tiles_sig(tiles) if os.path.exists(os.path.join(tiles, "index.json")) else None
    if boxes is None: boxes = UE.check_boxes(U.get("boxes") or []) if U.get("boxes") else []
    return {"boxes": boxes, "saved": U.get("saved"), "tiles_sig": U.get("tiles_sig"), "tiles_sig_now": now,
            "stale": bool(U.get("boxes")) and bool(U.get("tiles_sig")) and U.get("tiles_sig") != now, "preview": preview,
            "counts": erase_counts(tiles, boxes), "max_boxes": UE.MAX_BOXES, "size_range": list(UE.SIZE_RANGE)}

def save_erase(root, boxes):
    """검사 후 compiled/locomotion/user_erase.json 에 저장 (tiles_sig 함께). 빈 목록이면 파일을 지움 → 경로 또는 None."""
    UE = _erase_mod(); comp = os.path.join(root, "compiled"); out = UE.check_boxes(boxes)
    if not out:
        f = UE.path(comp)
        if os.path.exists(f): os.remove(f)
        return None
    return UE.save(comp, out, os.path.join(comp, "locomotion", "tiles"))

class H(http.server.SimpleHTTPRequestHandler):
    def deploy_block_reason(self):
        """웹에서 로봇에 넣기를 막는 이유 (공개 cloudflared 링크로 들어온 요청 등) — 빈 문자열이면 허용"""
        if not DEPLOY_ENABLED: return "이 포털은 웹에서 로봇에 넣기가 꺼져 있습니다 (켜려면 포털을 PORTAL_ROBOT_DEPLOY=1 로 띄우기) — 아래 터미널 명령을 쓰세요"
        if any(k.lower().startswith("cf-") for k in self.headers.keys()) or "cloudflare" in (self.headers.get("Cdn-Loop") or "").lower():
            return "공개 링크로는 로봇에 넣을 수 없습니다 — 노트북(또는 서버)에서 http://localhost:9092 로 열어서 하세요"
        return ""
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Cache-Control", "no-store"); super().end_headers()
    def log_message(self, fmt, *args): pass
    def send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); p = u.path
        if p in ("/", "/index.html", "/portal"):
            b = HTML.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if p == "/api/maps":
            return self.send_json({"maps": scan_maps(), "root": ROOT, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "rerun_base": os.environ.get("RERUN_BASE", ""), "public_url": public_url(), "build_enabled": True, "token_required": bool(TOKEN),
                                   "option_spec": {k: {"type": t, "default": d, "range": r} for k, (t, d, r) in OPTION_SPEC.items()}})
        if p == "/api/datasets":
            maps = scan_maps(); ds = scan_datasets()
            for d in ds: d["maps"] = [m["name"] for m in maps if m.get("mcap_dir") == d["path"]]
            return self.send_json({"datasets": ds, "roots": DATASET_ROOTS})
        if p == "/api/jobs":
            return self.send_json({"jobs": JOBS.view(), "container": CONTAINER})
        if p == "/api/classdicts":
            return self.send_json({"classdicts": CD.list_all(), "roles": CD.ROLES, "role_cost": CD.ROLE_GROUND_COST, "ade_labels": ADE_LABELS,
                                   "models": CD.MODELS, "default_model": CD.DEFAULT_MODEL, "labels": LABELS})
        if p.startswith("/api/maps/") and p.endswith("/raisin"):           # raisin Load Map 용 zip: <맵이름>/<맵이름>.pcd + semantic/
            name = os.path.basename(p[len("/api/maps/"):-len("/raisin")]); q = urllib.parse.parse_qs(u.query)
            man = os.path.join(OUT, name, "compiled", "map_manifest.json")
            if not os.path.exists(man): return self.send_json({"error": "no map"}, 404)
            mname = q.get("map_name", [name])[0]; road = int(q.get("road", ["90"])[0]); cwx = q.get("cwext", ["0"])[0] == "1"
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", mname): return self.send_json({"error": "맵 이름은 영문/숫자/_/- 만"}, 400)
            if not (0 <= road <= 100): return self.send_json({"error": "road 0~100"}, 400)
            exp = os.path.join(OUT, name, "compiled", "export"); os.makedirs(exp, exist_ok=True); out = os.path.join(exp, f"{mname}_raisin_r{road}" + ("_cwext" if cwx else "") + ".zip")
            dep = os.path.join(OUT, name, "compiled", "session_costmap_occ.npz")
            if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(dep):
                try:
                    from package import export_pcd; export_pcd.export_raisin_map_zip(man, out, mname, road, cwx)
                except Exception as e: return self.send_json({"error": f"raisin 맵 생성 실패: {e}"}, 500)
            return self.send_json({"ok": True, "path": f"output/{name}/compiled/export/{os.path.basename(out)}", "bytes": os.path.getsize(out)})
        if p.startswith("/api/maps/") and p.endswith("/robot_package"):    # 로봇 맵 패키지: <맵이름>/{<맵이름>.pcd 위치추정, voxel3d_tiles 보행, …} — scripts/package/robot_map_package.py
            name = os.path.basename(p[len("/api/maps/"):-len("/robot_package")]); q = urllib.parse.parse_qs(u.query)
            root = os.path.join(OUT, name)
            if not os.path.exists(os.path.join(root, "compiled", "map_manifest.json")): return self.send_json({"error": "no map"}, 404)
            mname = q.get("map_name", [""])[0]; tiles = q.get("tiles", ["auto"])[0]
            try: lv = float(q.get("loc_voxel", ["0.25"])[0])
            except ValueError: return self.send_json({"error": "loc_voxel"}, 400)
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", mname): return self.send_json({"error": "맵 이름은 영문/숫자/_/- 만 (64자 이하)"}, 400)
            if not re.fullmatch(r"[A-Za-z0-9_]{1,32}", tiles): return self.send_json({"error": "tiles"}, 400)
            msgs = []
            try:
                from package import robot_map_package as RMP
                d, zp = RMP.build(root, mname, lv, tiles, make_zip=True, log=msgs.append)
            except Exception as e: return self.send_json({"error": f"로봇 맵 패키지 생성 실패: {e}"}, 500)
            rel = os.path.relpath(d, ROOT)
            return self.send_json({"ok": True, "path": os.path.relpath(zp, ROOT), "dir": rel, "bytes": os.path.getsize(zp), "log": msgs,
                                   "info": json.load(open(os.path.join(d, "map_info.json"))), "deploy": f"tools/deploy_robot_map.sh {rel} <로봇 이름 또는 user@주소>"})
        if p.startswith("/api/maps/") and p.endswith("/pcd"):
            name = os.path.basename(p[len("/api/maps/"):-len("/pcd")]); q = urllib.parse.parse_qs(u.query); src = q.get("source", ["voxels"])[0]
            if src not in ("voxels", "voxels_occ", "occupancy", "voxel3d", "voxel3d_tiles"): return self.send_json({"error": "source"}, 400)
            man = os.path.join(OUT, name, "compiled", "map_manifest.json")
            if not os.path.exists(man): return self.send_json({"error": "no map"}, 404)
            variant = re.sub(r"[^A-Za-z0-9_]", "", q.get("variant", [""])[0])[:32]; vsuf = ("_" + variant) if variant else ""   # voxel3d 변형 (예: iso025 = 2.5 cm 정육면체)
            if src == "voxel3d_tiles" and variant == "locomotion":            # 새 구조 보행 맵 (compiled/locomotion/tiles) zip
                td = os.path.join(OUT, name, "compiled", "locomotion", "tiles")
                if not os.path.exists(os.path.join(td, "index.json")): return self.send_json({"error": "이 지도에는 보행 맵(compiled/locomotion/tiles)이 없습니다"}, 404)
                exp = os.path.join(OUT, name, "compiled", "export"); os.makedirs(exp, exist_ok=True); out = os.path.join(exp, f"{name}_locomotion_tiles.zip")
                if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(os.path.join(td, "index.json")):
                    import zipfile
                    with zipfile.ZipFile(out + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
                        for f in sorted(os.listdir(td)): z.write(os.path.join(td, f), f"voxel3d_tiles/{f}")
                        sj = td + "_stair.json"
                        if os.path.exists(sj): z.write(sj, "voxel3d_tiles/stair.json")
                    os.replace(out + ".tmp", out)
                return self.send_json({"ok": True, "path": f"output/{name}/compiled/export/{os.path.basename(out)}", "legend": None, "bytes": os.path.getsize(out)})
            if src == "voxel3d_tiles":                                          # 3D prior 타일 묶음 (zip) — 로봇 적재용
                idx = os.path.join(OUT, name, "compiled", f"session_voxel3d{vsuf}_tiles", "index.json")
                if not os.path.exists(idx): return self.send_json({"error": "이 지도에는 3D prior(voxel3d) 가 없습니다 (F 단계 옵션 voxel3d)"}, 404)
                exp = os.path.join(OUT, name, "compiled", "export"); os.makedirs(exp, exist_ok=True); out = os.path.join(exp, f"{name}_voxel3d{vsuf}_tiles.zip")
                if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(idx):
                    try:
                        from package import export_pcd; export_pcd.export_voxel3d_zip(man, out, variant)
                    except Exception as e: return self.send_json({"error": f"zip 생성 실패: {e}"}, 500)
                rel = f"output/{name}/compiled/export/{name}_voxel3d{vsuf}_tiles.zip"
                return self.send_json({"ok": True, "path": rel, "legend": None, "bytes": os.path.getsize(out)})
            exclude = tuple(x for x in q.get("exclude", [""])[0].split(",") if x); min_nsem = int(q.get("min_nsem", ["0"])[0]); occf = q.get("occ", [""])[0]; occ_filter = None if occf == "" else occf == "1"
            fmt = q.get("format", ["rgb"])[0]
            if fmt not in ("rgb", "robot"): return self.send_json({"error": "format"}, 400)
            import hashlib; tag = hashlib.md5(f"{src}|{variant}|{','.join(sorted(exclude))}|{min_nsem}|{occ_filter}|{fmt}".encode()).hexdigest()[:8]
            fname = f"{name}.pcd" if q.get("robot_name", ["0"])[0] == "1" else (f"{name}_{src}{vsuf}" + (f"_no-{'-'.join(sorted(exclude))}" if exclude else "") + (f"_n{min_nsem}" if min_nsem else "") + ("" if occ_filter is None else ("_occ" if occ_filter else "_noocc")) + (f"_{fmt}" if fmt != "rgb" else "") + f"_{tag}.pcd")
            exp = os.path.join(OUT, name, "compiled", "export"); os.makedirs(exp, exist_ok=True); out = os.path.join(exp, fname)
            dep = os.path.join(OUT, name, "compiled", f"session_voxel3d{vsuf}.npz") if src == "voxel3d" else man
            if src == "voxel3d" and not os.path.exists(dep): return self.send_json({"error": f"voxel3d 변형 '{variant or 'default'}' 파일이 없습니다"}, 404)
            if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(dep):
                try:
                    from package import export_pcd; export_pcd.export(man, out, src, exclude, min_nsem, occ_filter, fmt, variant)
                except Exception as e: return self.send_json({"error": f"PCD 생성 실패: {e}"}, 500)
            rel = f"output/{name}/compiled/export/{fname}"
            return self.send_json({"ok": True, "path": rel, "legend": rel[:-4] + "_legend.json", "bytes": os.path.getsize(out)})
        if p == "/api/robots":
            d, rs = robots_public(); why = self.deploy_block_reason()
            return self.send_json({"enabled": not why, "reason": why, "defaults": d, "robots": rs, "file": os.path.relpath(ROBOTS_FILE, ROOT), "file_exists": os.path.exists(ROBOTS_FILE), "host": __import__("socket").gethostname()})
        if p.startswith("/api/robot_deploy/"):
            j = DEPLOYS.get(os.path.basename(p))
            if not j: return self.send_json({"error": "no job"}, 404)
            return self.send_json({"id": j["id"], "lines": j["lines"], "done": j["done"], "rc": j["rc"]})
        if p.startswith("/api/log/"):
            name = os.path.basename(p[len("/api/log/"):]); f = os.path.join(ROOT, "sessions", f"{name}_build.out")
            if not os.path.exists(f): return self.send_json({"error": "no log"}, 404)
            lines = open(f, errors="replace").read().splitlines()[-200:]
            return self.send_json({"name": name, "lines": lines})
        if p.startswith("/api/maps/") and p.endswith("/fill"):               # 보행 맵 '메울까요?' 후보 + 사용자 결정 (Potree 패널)
            name = os.path.basename(p[len("/api/maps/"):-len("/fill")]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            return self.send_json(fill_reply(root))
        if p.startswith("/api/maps/") and p.endswith("/erase"):              # 보행 맵 '지우기' 상자 + 상자별 지울 셀 수 (Potree ④ 패널)
            name = os.path.basename(p[len("/api/maps/"):-len("/erase")]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            try: return self.send_json(erase_reply(root))
            except ValueError as e: return self.send_json({"error": f"user_erase.json 이상: {e}"}, 500)
        if p.startswith("/api/maps/") and p.endswith("/missions"):           # 경로별 미션(웨이포인트 액션·구간 모드) 모델 목록 (Potree 미션 패널)
            name = os.path.basename(p[len("/api/maps/"):-len("/missions")]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            return self.send_json(missions_reply(root))
        if p.startswith("/api/maps/") and p.endswith("/waypoints"):          # Potree 뷰어에서 찍은 사용자 웨이포인트 목록
            name = os.path.basename(p[len("/api/maps/"):-len("/waypoints")]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            return self.send_json(user_paths_reply(root))
        return self.serve_static()
    def serve_static(self):
        """정적 파일 + HTTP Range(206). Potree 2.0 뷰어는 octree.bin 을 노드마다 바이트 범위로 읽는다 (기본 핸들러는 Range 를 무시하고 전체를 보냄)."""
        rng = self.headers.get("Range"); path = self.translate_path(self.path)
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip()) if rng else None
        if not m or not os.path.isfile(path) or (m.group(1) == "" and m.group(2) == ""): return super().do_GET()
        size = os.path.getsize(path)
        if m.group(1) == "": start, end = max(0, size - int(m.group(2))), size - 1
        else: start, end = int(m.group(1)), min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
        if start > end or start >= size:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
        self.send_response(206); self.send_header("Content-Type", self.guess_type(path)); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}"); self.send_header("Content-Length", str(end - start + 1)); self.end_headers()
        with open(path, "rb") as f:
            f.seek(start); left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk: break
                self.wfile.write(chunk); left -= len(chunk)
    def do_POST(self):
        u = urllib.parse.urlparse(self.path); p = u.path
        if TOKEN and self.headers.get("X-Portal-Token", "") != TOKEN: return self.send_json({"error": "토큰 필요"}, 401)
        n = int(self.headers.get("Content-Length", "0") or 0); body = {}
        if n:
            try: body = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception: return self.send_json({"error": "JSON 파싱 실패"}, 400)
        if p == "/api/build":
            try:
                path, spec = make_yaml(body); JOBS.add(spec["name"], path, spec)
            except ValueError as e: return self.send_json({"error": str(e)}, 400)
            except Exception as e: return self.send_json({"error": f"내부 오류: {e}"}, 500)
            return self.send_json({"ok": True, "name": spec["name"], "yaml": os.path.relpath(path, ROOT), "spec": spec})
        if p.startswith("/api/jobs/") and p.endswith("/cancel"):
            name = p[len("/api/jobs/"):-len("/cancel")]
            return self.send_json({"ok": JOBS.cancel(name)})
        if p == "/api/classdicts":
            try:
                path = CD.save(body); return self.send_json({"ok": True, "path": os.path.relpath(path, ROOT), "classdict": CD.load(body["name"])})
            except ValueError as e: return self.send_json({"error": str(e)}, 400)
            except Exception as e: return self.send_json({"error": f"내부 오류: {e}"}, 500)
        if p.startswith("/api/classdicts/") and p.endswith("/delete"):
            name = os.path.basename(p[len("/api/classdicts/"):-len("/delete")])
            if name == "default": return self.send_json({"error": "default 는 삭제 불가"}, 400)
            f = os.path.join(CD.DIR, f"{name}.json")
            if os.path.exists(f): os.remove(f)
            return self.send_json({"ok": True})
        if p == "/api/robot_deploy":    # 로봇 맵 패키지를 로봇 log/map/<이름>/ 에: {dir, robot | target(+save_name), ws, password, dry_run, forget_host}
            why = self.deploy_block_reason()
            if why: return self.send_json({"error": why}, 403)
            password = str(body.get("password", "") or "")
            if not password: return self.send_json({"error": "로봇 비밀번호를 입력하세요 (매번 입력, 저장하지 않음)"}, 400)
            # output/ 안인지는 링크를 풀기 전 경로로 본다 (output/<맵> 이 /data2 로 가는 링크인 맵도 있음, ".." 는 normpath 가 정리해 막힘)
            pkg_lex = os.path.normpath(os.path.join(ROOT, str(body.get("dir", "")))); pkg = os.path.realpath(pkg_lex)
            if not (pkg_lex.startswith(os.path.normpath(OUT) + os.sep) and os.path.basename(os.path.dirname(pkg_lex)) == "robot"
                    and os.path.isfile(os.path.join(pkg, os.path.basename(pkg) + ".pcd"))): return self.send_json({"error": "패키지 폴더가 아닙니다 (먼저 Deploy to robot)"}, 400)
            ws = str(body.get("ws", "") or "").strip()
            if ws and not re.fullmatch(r"[A-Za-z0-9._/~-]{1,200}", ws): return self.send_json({"error": "워크스페이스 경로: 영문·숫자·. _ / ~ - 만"}, 400)
            robot = str(body.get("robot", "") or ""); target = str(body.get("target", "") or "").strip(); save = str(body.get("save_name", "") or "").strip()
            _, rs = robots_public()
            if robot:
                if robot not in [r["name"] for r in rs]: return self.send_json({"error": f"로봇 목록에 없는 이름: {robot}"}, 400)
                target = robot
            else:
                m = re.fullmatch(r"(?:([a-z_][a-z0-9_.-]{0,31})@)?([A-Za-z0-9._-]{1,253})(?::(\d{1,5}))?", target)
                if not m: return self.send_json({"error": "주소는 [user@]주소[:포트] (예: raion@192.168.0.10)"}, 400)
                if save:
                    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", save): return self.send_json({"error": "저장할 이름: 영문·숫자·_·- 만"}, 400)
                    try: save_robot(save, m[1], m[2], int(m[3]) if m[3] else None, ws)
                    except Exception as e: return self.send_json({"error": f"로봇 목록 저장 실패: {e}"}, 500)
                    target = save
            args = [pkg, target] + (["--ws", ws] if ws else []) + (["--dry-run"] if body.get("dry_run") else []) + (["--forget-host"] if body.get("forget_host") else [])
            try: jid = start_deploy(args, target, password)
            except ValueError as e: return self.send_json({"error": str(e)}, 409)
            return self.send_json({"ok": True, "id": jid, "robot": target, "saved": bool(save and not robot)})
        if p.startswith("/api/maps/") and p.endswith("/fill"):   # 메우기 결정 저장 {decisions: {"<id>": "fill"|"skip"}, cand_sig} → compiled/locomotion/user_fill.json (다음 로봇 패키지에 반영)
            name = os.path.basename(p[len("/api/maps/"):-len("/fill")]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            try: f = save_fill(root, body.get("decisions"), body.get("cand_sig"))
            except ValueError as e: return self.send_json({"error": str(e)}, 409 if "바뀜" in str(e) else 400)
            if os.getuid() == 0: st = os.stat(ROOT); os.chown(f, st.st_uid, st.st_gid)
            return self.send_json({**fill_reply(root), "ok": True})
        if p.startswith("/api/maps/") and p.endswith("/erase"):   # 지우기 상자 저장 {boxes: [{id, c:[x,y,z], s:[sx,sy,sz], yaw, note}]} · {boxes, preview: true} 는 저장 없이 셀 수만
            name = os.path.basename(p[len("/api/maps/"):-len("/erase")]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            UE = _erase_mod()
            try:
                boxes = UE.check_boxes(body.get("boxes"))
                if body.get("preview"): return self.send_json(erase_reply(root, boxes, preview=True))
                f = save_erase(root, boxes)
            except ValueError as e: return self.send_json({"error": str(e)}, 400)
            except Exception as e: return self.send_json({"error": f"내부 오류: {e}"}, 500)
            if f and os.getuid() == 0: st = os.stat(ROOT); os.chown(f, st.st_uid, st.st_gid)
            return self.send_json({**erase_reply(root), "ok": True, "file": os.path.relpath(f, ROOT) if f else None})
        if p.startswith("/api/maps/") and "/missions" in p:    # 미션 저장 {label, behaviors, modes, speeds, laps, record} · {…, preview: true} → XML 미리보기 · 삭제 /missions/<label>/delete
            rest = p[len("/api/maps/"):]; name = os.path.basename(rest.split("/missions")[0]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            from package import auto_waypoints as AW, mission_bt as MB
            msgs = []
            try:
                if rest.endswith("/missions"):
                    path = next((j for j in AW.load_user_paths(root) if j["label"] == body.get("label")), None)
                    if not path: return self.send_json({"error": f"저장된 경로 '{body.get('label')}' 가 없습니다 — 경로부터 저장하세요"}, 400)
                    if body.get("preview"):
                        m = MB.fit_to_path(MB.check_model(body, body["points"]), path["points"])[0] if body.get("points") is not None else MB.check_model(body, path["points"])
                        frame = body.get("frame") or name
                        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", frame): return self.send_json({"error": "frame 이름"}, 400)
                        wps = [{"frame": frame, "x": q[0], "y": q[1], "behaviors": m["behaviors"][i]} for i, q in enumerate(m["points"])]
                        return self.send_json({"xml": MB.build_xml(m["label"], wps, m["modes"], m["speeds"], m["laps"], m["record"], None, MB.load_params(root)), "frame": frame})
                    if body.get("points") is not None:          # 패널이 본 점 — 그 사이 경로가 바뀌었으면 좌표로 다시 맞춰 저장 (번호로 붙이면 액션이 다른 점에 감)
                        m0, same, lost = MB.fit_to_path(MB.check_model(body, body["points"]), path["points"])
                        if not same: msgs.append(f"경로가 그 사이 바뀌어 같은 좌표의 점·구간에 맞춰 저장" + (f" (못 옮긴 액션 {lost} 개)" if lost else ""))
                        body = {**body, **m0}
                    f = MB.save_model(root, body, path["points"])
                    if os.getuid() == 0: st = os.stat(ROOT); os.chown(f, st.st_uid, st.st_gid); os.chown(os.path.dirname(f), st.st_uid, st.st_gid)
                elif rest.endswith("/delete"):
                    MB.delete_model(root, rest.split("/missions/")[-1][:-len("/delete")])
                else: return self.send_json({"error": "unknown"}, 404)
                upd = refresh_package_paths(root, msgs.append)
            except ValueError as e: return self.send_json({"error": str(e)}, 400)
            except Exception as e: return self.send_json({"error": f"내부 오류: {e}"}, 500)
            return self.send_json(missions_reply(root, {"ok": True, "updated_packages": upd, "log": msgs}))
        if p.startswith("/api/maps/") and "/waypoints" in p:   # 사용자 웨이포인트 저장 {label, points} · 삭제 /waypoints/<label>/delete
            rest = p[len("/api/maps/"):]; name = os.path.basename(rest.split("/waypoints")[0]); root = os.path.join(OUT, name)
            if not os.path.isdir(os.path.join(root, "compiled")): return self.send_json({"error": "no map"}, 404)
            from package import auto_waypoints as AW
            msgs = []
            try:
                if rest.endswith("/waypoints"):
                    from package import walkable_surface as WS
                    _, P = AW.check_user_path(body.get("label"), body.get("points"))
                    bad = WS.off_surface(root, P)                     # 뷰어가 고른 점이 정말 갈 수 있는 면의 지도 점인지 (walkable.bin 없으면 검사 생략)
                    if bad: return self.send_json({"error": f"갈 수 있는 면 밖의 점: {', '.join(str(i) for i in bad[:20])} 번 — 옮기거나 지우세요"}, 400)
                    f = AW.save_user_path(root, body.get("label"), body.get("points"))
                    if os.getuid() == 0: st = os.stat(ROOT); os.chown(f, st.st_uid, st.st_gid); os.chown(os.path.dirname(f), st.st_uid, st.st_gid)
                elif rest.endswith("/delete"):
                    label = rest.split("/waypoints/")[-1][:-len("/delete")]
                    if not AW.LABEL_RE.fullmatch(label): return self.send_json({"error": "경로 이름"}, 400)
                    f = os.path.join(AW.user_path_dir(root), f"{label}.json")
                    if os.path.exists(f): os.remove(f)
                else: return self.send_json({"error": "unknown"}, 404)
                upd = refresh_package_paths(root, msgs.append)
            except ValueError as e: return self.send_json({"error": str(e)}, 400)
            except Exception as e: return self.send_json({"error": f"내부 오류: {e}"}, 500)
            return self.send_json(user_paths_reply(root, {"ok": True, "updated_packages": upd, "log": msgs}))
        if p == "/api/datasets/rescan":
            _ds_cache["t"] = 0; return self.send_json({"datasets": scan_datasets()})
        return self.send_json({"error": "unknown"}, 404)

JOBS = Jobs()
print(f"Map Portal: http://localhost:{PORT}/  (serving {ROOT}; datasets {DATASET_ROOTS}; builds in container {CONTAINER})", flush=True)
http.server.ThreadingHTTPServer(("0.0.0.0", PORT), functools.partial(H, directory=ROOT)).serve_forever()
