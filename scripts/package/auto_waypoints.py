#!/usr/bin/env python3
"""매핑 경로 → 로봇 웨이포인트 파일 (raisin_lidar_slam_plugin 의 LidarSlam::writeAutoWaypoints 와 같은 규칙).

  <맵 폴더>/paths/<name>_forward.txt, <name>_reverse.txt   한 줄 = "<name> x y 0 0 0 0" (frame x y z use_z yaw use_yaw)
  로봇: GUI 지도 창 → 웨이포인트 불러오기 → <name>_forward / _reverse (navigation 플러그인이 log/map/<name>/paths/<파일>.txt 를 읽음).

규칙 (lidar_slam 과 같게 둬야 로봇이 저장한 맵과 같은 웨이포인트가 나온다):
  - 키프레임 위치를 따라 이동 거리(3D)가 spacing(기본 7 m) 이상 쌓일 때마다 그 키프레임 한 점, 처음·끝 점은 항상.
  - set_waypoints 서비스가 uint8 로 세므로 255 점 안에 들어가게 spacing 을 path_length / 253 까지 늘린다.
  - z 는 0 (use_z 0): 로봇은 지도 위 2D 위치로 간다.

사용: python auto_waypoints.py <keyframes_tum.txt> <맵 폴더> <name> [--spacing 7]
"""
import argparse, glob, json, os, re, time
import numpy as np

MAX_SERVICE_WAYPOINTS = 255


def read_tum_xyz(path):
    """TUM 궤적("stamp x y z qx qy qz qw", # 주석) → (N, 3) 위치."""
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    return np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows], dtype=np.float64).reshape(-1, 3)


def auto_waypoints(P, spacing=7.0):
    """(N,3) 키프레임 위치 → (웨이포인트 (M,3), 실제 spacing, 경로 길이). 점이 2 개 미만이면 빈 배열."""
    P = np.asarray(P, dtype=np.float64)
    if spacing <= 0 or len(P) < 2: return np.zeros((0, 3)), spacing, 0.0
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    length = float(step.sum())
    used = max(spacing, length / (MAX_SERVICE_WAYPOINTS - 2.0))
    out, travelled = [P[0]], 0.0
    for i in range(1, len(P) - 1):
        travelled += step[i - 1]
        if travelled >= used:
            out.append(P[i]); travelled = 0.0
    out.append(P[-1])
    return np.array(out), used, length


def write_paths(map_dir, name, W, stem=None):
    """<map_dir>/paths/<stem>_forward.txt · _reverse.txt (stem 기본 = 맵 이름). 줄 앞 frame 은 항상 맵 이름. 반환: 두 파일 경로."""
    d = os.path.join(map_dir, "paths"); os.makedirs(d, exist_ok=True)
    files = []
    for suffix, pts in (("forward", W), ("reverse", W[::-1])):
        p = os.path.join(d, f"{stem or name}_{suffix}.txt")
        with open(p, "w") as f:
            for x, y, _ in pts: f.write(f"{name} {x:.9g} {y:.9g} 0 0 0 0\n")
        files.append(p)
    return files


# ── 사용자가 Potree 뷰어에서 찍은 웨이포인트 ──
# 원본: <세션>/compiled/waypoints/<label>.json {"label", "points": [[x, y, z], ...], "saved_at"} (포털 /api/maps/<세션>/waypoints 가 씀).
# 로봇 패키지를 만들 때마다 paths/<label>_forward.txt · _reverse.txt 로 같이 들어간다 (robot_map_package.py) — 다시 빌드해도 남게 원본은 패키지 밖에 둔다.
LABEL_RE = re.compile(r"[A-Za-z0-9_-]{1,48}")


def user_path_dir(root):
    return os.path.join(root, "compiled", "waypoints")


def check_user_path(label, points):
    """검사 후 (label, (N,3) float 배열). 틀리면 ValueError."""
    if not isinstance(label, str) or not LABEL_RE.fullmatch(label): raise ValueError("경로 이름: 영문·숫자·_·- 만, 48자 이하")
    try: P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    except Exception: raise ValueError("points 는 [[x, y, z], ...]")
    if len(P) < 1: raise ValueError("웨이포인트가 없습니다")
    if len(P) > MAX_SERVICE_WAYPOINTS: raise ValueError(f"웨이포인트 {len(P)} 개: 로봇 set_waypoints 는 {MAX_SERVICE_WAYPOINTS} 개까지")
    if not np.isfinite(P).all() or np.abs(P).max() > 1e5: raise ValueError("좌표 값이 이상합니다")
    return label, P


def save_user_path(root, label, points):
    label, P = check_user_path(label, points)
    d = user_path_dir(root); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{label}.json"); tmp = p + ".tmp"
    json.dump({"label": label, "points": np.round(P, 3).tolist(), "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(tmp, "w"), ensure_ascii=False)
    os.replace(tmp, p); return p


def load_user_paths(root):
    """[{"label", "points", "saved_at"}] (이름순). 깨진 파일은 건너뜀."""
    d = user_path_dir(root); out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            j = json.load(open(f)); check_user_path(j.get("label"), j.get("points")); out.append(j)
        except Exception: continue
    return out


def write_user_paths(map_dir, name, root, log=print):
    """root 의 사용자 경로를 전부 <map_dir>/paths/ 에 쓴다. 맵 이름과 같은 label 은 자동 경로 파일과 겹쳐서 건너뜀. 반환: [{"label", "points", "files"}]."""
    out = []
    for j in load_user_paths(root):
        if j["label"] == name:
            log(f"경고: 사용자 경로 '{j['label']}' 는 맵 이름과 같아 자동 경로 파일과 겹칩니다 — 건너뜀 (이름을 바꿔 다시 저장하세요)"); continue
        P = np.asarray(j["points"], dtype=np.float64).reshape(-1, 3)
        write_paths(map_dir, name, P, stem=j["label"])
        out.append({"label": j["label"], "points": int(len(P)), "files": [f"paths/{j['label']}_forward.txt", f"paths/{j['label']}_reverse.txt"]})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj"); ap.add_argument("map_dir"); ap.add_argument("name"); ap.add_argument("--spacing", type=float, default=7.0)
    a = ap.parse_args()
    W, used, length = auto_waypoints(read_tum_xyz(a.traj), a.spacing)
    if not len(W): raise SystemExit("키프레임이 2 개 미만이라 웨이포인트를 만들 수 없습니다")
    for p in write_paths(a.map_dir, a.name, W): print(p)
    print(f"웨이포인트 {len(W)} 개, 간격 {used:.2f} m, 경로 {length:.1f} m")
