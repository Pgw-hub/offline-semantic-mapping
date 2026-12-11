#!/usr/bin/env python3
"""사용자 경로 + 웨이포인트별 액션 + 구간별 모드 → 로봇 미션 behavior tree XML.

로봇 GUI 지도 창의 Mission 도구(raisin_gui_map_window_mission.cpp, mapWindow::buildMissionXml)와 **바이트 단위로 같은** 파일을 만든다.
그래서 로봇에서는 GUI 가 직접 저장한 미션과 구별되지 않는다:
  - 위치: <로봇 워크스페이스>/log/map/<맵 이름>/missions/<미션 이름>.xml  (로봇 패키지 안 missions/ 폴더 그대로)
  - GUI 지도 창 Mission 목록에 뜨고(mission/list_files), 불러와 고치고(@mission-editor 모델·해시), Run(mission/load_tree) 할 수 있다.
  - raisin_behavior_tree_plugin 이 트리를 파싱할 때 노드·포트를 다시 검사한다.
기준 버전: raisin_gui 87ce5505 · raisin_plugin 63401ea2 (12/04 로봇 release). GUI 쪽 buildMissionXml 이 바뀌면 이 파일도 같이 바꿀 것
(검사: tests/mission_bt_golden.sh — GUI 소스에서 그 함수를 그대로 떼어 컴파일해 비교).

모델 (compiled/missions/<label>.json, 포털 /api/maps/<세션>/missions 가 씀):
  {"label": 경로 이름, "points": [[x, y, z], ...]  ← 저장할 때의 경로 점 (경로가 바뀌면 좌표로 다시 맞춤),
   "behaviors": [[{"type", "param"}], ...]  점마다,  "modes": [...], "speeds": [...]  구간마다 (점 수 − 1),
   "laps": 1, "record": false, "saved_at"}
  액션 type: rotate(초) capture wait(초) standup sitdown — GUI 목록과 같아야 GUI 에서 다시 고칠 수 있다.
  구간 mode: flat stair ramp  (stair·ramp = obstacle layer 끔 + 비전 보행 제어기 + ThetaStar)
  구간 speed: slow medium fast

제어기·플래너 이름·속도(m/s)·시간 제한은 XML 안에 값으로 들어간다 (GUI 와 같음). 기본값 = GUI config/params.yaml.
다르게 쓰는 로봇이면 <세션>/compiled/missions/params.json 에 {"controller_stair": "...", ...} 로 덮어쓴다 (키 = GUI 파라미터 이름에서 mission_ 뺀 것).

사용:
  python mission_bt.py <세션 폴더> <맵 이름> <출력 missions 폴더>      모델 전부 → XML
  python mission_bt.py --reframe <missions 폴더> <옛 이름> <새 이름>     맵 이름을 바꿔 배포할 때 (deploy_robot_map.sh --name)
"""
import argparse, glob, json, math, os, re, sys, time

FORMAT_VERSION = 1
MARKER = "@mission-editor"
MAX_WAYPOINTS = 255          # set_waypoints 가 uint8 로 셈 (auto_waypoints.MAX_SERVICE_WAYPOINTS 와 같음)
LABEL_RE = re.compile(r"[A-Za-z0-9_-]{1,48}")

# GUI kCatalog: type → (파라미터 있음, 기본값, 스스로 로봇을 움직임 = 명령 흐름을 mission 으로 바꿔야 함)
CATALOG = {"rotate": (True, 13.0, True), "capture": (False, 0.0, False), "wait": (True, 5.0, False),
           "standup": (False, 0.0, False), "sitdown": (False, 0.0, False)}
MODES = {"flat": ("Flat", True), "stair": ("Stair", False), "ramp": ("Ramp", False)}     # key → (트리 ID 앞부분, obstacle layer 켬)
SPEEDS = {"slow": "Slow", "medium": "Medium", "fast": "Fast"}

# GUI raisin_gui_map_window config/params.yaml 의 mission_* (기준 버전 값)
DEFAULT_PARAMS = {
    "listen_navigation": "vel_cmd/autonomy", "listen_mission": "vel_cmd/mission",
    "controller_flat": "blind_locomotion", "controller_stair": "vision_locomotion", "controller_ramp": "vision_locomotion",
    "planner_flat": "SmacLattice", "planner_stair": "ThetaStar", "planner_ramp": "ThetaStar",
    "speed_slow_mps": 0.75, "speed_medium_mps": 1.0, "speed_fast_mps": 2.5,
    "controller_retry_attempts": 600, "rotate_yaw_rate": 0.5,
    "navigate_timeout_s": 120.0, "dock_timeout_s": 240.0, "localize_timeout_s": 60.0,
    "undock_timeout_s": 60.0, "ready_timeout_s": 180.0, "costmap_layer": "obstacle_layer",
}


# ── GUI 와 같은 작은 도구들 ──
def content_hash(text):
    """FNV-1a 64 (GUI contentHash) — UTF-8 바이트 기준."""
    h = 1469598103934665603
    for c in text.encode("utf-8"):
        h ^= c; h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def xml_attr(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def xml_comment(s):
    i = s.find("--")
    while i != -1:
        s = s[:i] + "- -" + s[i + 2:]; i = s.find("--", i + 2)
    return s


def json_str(s):
    return '"' + "".join("\\" + c if c in '"\\' else c for c in s) + '"'


def num(v):
    """printf("%.6g") — 파이썬 % 포맷이 C 와 같은 규칙."""
    return "%.6g" % float(v)


def mode_of(k): return k if k in MODES else "flat"
def speed_of(k): return k if k in SPEEDS else "medium"


def params_with(over=None):
    P = dict(DEFAULT_PARAMS)
    for k, v in (over or {}).items():
        if k not in P: raise ValueError(f"모르는 미션 파라미터: {k}")
        P[k] = type(P[k])(v)
    return P


def build_xml(name, waypoints, modes, speeds, laps=1, record=False, home=None, params=None):
    """mapWindow::buildMissionXml 을 그대로 옮김. waypoints = [{"frame", "x", "y", "behaviors": [{"type", "param"}]}]."""
    P = params_with(params)
    mps = {"slow": P["speed_slow_mps"], "medium": P["speed_medium_mps"], "fast": P["speed_fast_mps"]}
    ctrl = lambda k: P["controller_" + mode_of(k)]
    plan = lambda k: P["planner_" + mode_of(k)]
    mode_id = lambda k: MODES[mode_of(k)][0] + "Mode"
    speed_id = lambda k: SPEEDS[speed_of(k)] + "Speed"
    frame = waypoints[0]["frame"] if waypoints else ""
    last_mode, last_speed, used_modes, used_speeds = "", "", [], []
    t = []
    t.append('<root BTCPP_format="4" main_tree_to_execute="Mission">\n\n  <BehaviorTree ID="Mission">\n'
             f'    <SequenceWithMemory name="{xml_attr(name)}">\n\n      <ListenTo source="{xml_attr(P["listen_navigation"])}"/>\n\n')
    if record: t.append("      <StartRecording/>\n\n")
    if home:
        t.append(f'      <TransitionToState name="start.ready" goal="{xml_attr(ctrl("flat"))}" timeout_s="{num(P["ready_timeout_s"])}"/>\n'
                 f'      <SubTree ID="{mode_id("flat")}"/>\n'
                 f'      <LocalizeOnMap name="start.localize" map="{xml_attr(frame)}" x="{num(home["x"])}" y="{num(home["y"])}" yaw="{num(home.get("yaw", 0.0))}" timeout_s="{num(P["localize_timeout_s"])}"/>\n'
                 f'      <Dock name="start.undock" mode="undock" timeout_s="{num(P["undock_timeout_s"])}"/>\n'
                 f'      <ListenTo source="{xml_attr(P["listen_navigation"])}"/>\n\n')
        used_modes.append("flat"); last_mode = ""
    if laps > 1: t.append(f'      <Repeat num_cycles="{laps}">\n      <SequenceWithMemory name="route">\n')
    for i, w in enumerate(waypoints):
        label = f"wp{i + 1}"
        mode = (modes[0] if modes else "flat") if i == 0 else (modes[i - 1] if i - 1 < len(modes) else "flat")
        if mode != last_mode:
            t.append(f'      <SubTree ID="{mode_id(mode)}"/>\n')
            if mode not in used_modes: used_modes.append(mode)
            last_mode = mode
        speed = (speeds[0] if speeds else "medium") if i == 0 else (speeds[i - 1] if i - 1 < len(speeds) else "medium")
        if speed != last_speed:
            t.append(f'      <SubTree ID="{speed_id(speed)}"/>\n')
            if speed not in used_speeds: used_speeds.append(speed)
            last_speed = speed
        t.append(f'      <NavigateTo name="{label}" frame="{xml_attr(w["frame"])}" x="{num(w["x"])}" y="{num(w["y"])}" label="{label}" timeout_s="{num(P["navigate_timeout_s"])}"/>\n')
        bs = w.get("behaviors") or []
        if not bs: continue
        drives = any(CATALOG.get(b["type"], (0, 0, False))[2] for b in bs)
        if drives: t.append(f'      <ListenTo source="{xml_attr(P["listen_mission"])}"/>\n')
        for k, b in enumerate(bs):
            bn = f"{label}.b{k + 1}"; ty = b["type"]; prm = float(b.get("param", 0.0))
            if ty == "rotate": t.append(f'      <Rotate name="{bn}" yaw_rate="{num(P["rotate_yaw_rate"])}" duration_s="{num(prm)}"/>\n')
            elif ty == "capture": t.append(f'      <CaptureImage name="{bn}" label="{label}"/>\n')
            elif ty == "wait": t.append(f'      <Sleep name="{bn}" msec="{int(prm * 1000.0)}"/>\n')
            elif ty == "standup":
                nxt = modes[i] if i < len(modes) else "flat"
                t.append(f'      <TransitionToState name="{bn}" goal="{xml_attr(ctrl(nxt))}" timeout_s="{num(P["ready_timeout_s"])}"/>\n')
            elif ty == "sitdown": t.append(f'      <TransitionToState name="{bn}" goal="sit_down" timeout_s="{num(P["ready_timeout_s"])}"/>\n')
        if drives: t.append(f'      <ListenTo source="{xml_attr(P["listen_navigation"])}"/>\n')
    if laps > 1: t.append("      </SequenceWithMemory>\n      </Repeat>\n")
    if home:
        t.append("\n")
        if last_mode != "flat":
            t.append(f'      <SubTree ID="{mode_id("flat")}"/>\n')
            if "flat" not in used_modes: used_modes.append("flat")
        t.append(f'      <NavigateTo name="home" frame="{xml_attr(frame)}" x="{num(home["x"])}" y="{num(home["y"])}" yaw="{num(home.get("yaw", 0.0))}" label="home" timeout_s="{num(P["navigate_timeout_s"])}"/>\n'
                 "      <Fallback>\n"
                 f'      <Dock name="dock" timeout_s="{num(P["dock_timeout_s"])}" outcome="{{dock_outcome}}"/>\n'
                 '      <Sequence name="dock.abort">\n'
                 "      <ScriptCondition code=\"dock_outcome == 'approach_tag_lost'\"/>\n"
                 f'      <TransitionToState name="dock.sitdown" goal="sit_down" timeout_s="{num(P["ready_timeout_s"])}"/>\n'
                 "      </Sequence>\n      </Fallback>\n")
    if record: t.append("\n      <StopRecording/>\n")
    t.append("\n    </SequenceWithMemory>\n  </BehaviorTree>\n")
    for k in used_modes:
        t.append(f'\n  <BehaviorTree ID="{mode_id(k)}">\n    <Sequence>\n'
                 f'      <SetCostmapLayer layer="{xml_attr(P["costmap_layer"])}" scope="BOTH" enabled="{"true" if MODES[mode_of(k)][1] else "false"}"/>\n'
                 f'      <SetPlanner planner="{xml_attr(plan(k))}"/>\n'
                 f'      <RetryUntilSuccessful num_attempts="{P["controller_retry_attempts"]}">\n'
                 f'        <LoadController controller="{xml_attr(ctrl(k))}"/>\n'
                 "      </RetryUntilSuccessful>\n    </Sequence>\n  </BehaviorTree>\n")
    for k in used_speeds:
        t.append(f'\n  <BehaviorTree ID="{speed_id(k)}">\n    <SetSpeed speed="{num(mps[speed_of(k)])}"/>\n  </BehaviorTree>\n')
    t.append("\n</root>\n")
    tree = "".join(t)

    m = ["{", json_str("version"), ":", str(FORMAT_VERSION), ",", json_str("name"), ":", json_str(name), ",",
         json_str("frame"), ":", json_str(frame), ",", json_str("waypoints"), ":["]
    for i, w in enumerate(waypoints):
        if i: m.append(",")
        m += ["{", json_str("x"), ":", num(w["x"]), ",", json_str("y"), ":", num(w["y"]), ",", json_str("frame"), ":", json_str(w["frame"]), ",", json_str("behaviors"), ":["]
        m.append(",".join("{" + json_str("type") + ":" + json_str(b["type"]) + "," + json_str("param") + ":" + num(b.get("param", 0.0)) + "}" for b in (w.get("behaviors") or [])))
        m.append("]}")
    m += ["],", json_str("laps"), ":", str(laps), ",", json_str("record"), ":", "true" if record else "false"]
    if home: m += [",", json_str("home"), ":{", json_str("x"), ":", num(home["x"]), ",", json_str("y"), ":", num(home["y"]), ",", json_str("yaw"), ":", num(home.get("yaw", 0.0)), "}"]
    m += [",", json_str("speeds"), ":[", ",".join(json_str(s) for s in speeds), "]"]
    m += [",", json_str("modes"), ":[", ",".join(json_str(s) for s in modes), "],", json_str("hash"), ":", json_str(content_hash(tree)), "}"]
    model = "".join(m)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f"<!-- {MARKER} v{FORMAT_VERSION}\n"
            "     Written by the map window's Mission tool. The JSON below is the editor's own\n"
            "     model; the tree under it is compiled from it. Editing the tree by hand is fine,\n"
            "     but the hash below stops matching and the editor warns on load that saving\n"
            "     would replace your edit with the model above.\n"
            f"     {xml_comment(model)}\n"
            "-->\n\n" + tree)


# ── 모델 (세션 폴더 compiled/missions/<label>.json) ──
def mission_dir(root): return os.path.join(root, "compiled", "missions")


def check_model(m, points=None):
    """포털에서 받은 미션 모델 검사·정리. points 가 있으면 그 경로 점 수에 맞춘다. 틀리면 ValueError."""
    if not isinstance(m, dict): raise ValueError("미션 모델이 객체가 아닙니다")
    label = m.get("label")
    if not isinstance(label, str) or not LABEL_RE.fullmatch(label): raise ValueError("미션(경로) 이름: 영문·숫자·_·- 만, 48자 이하")
    pts = points if points is not None else m.get("points")
    try: pts = [[float(v) for v in p[:3]] for p in pts]
    except Exception: raise ValueError("points 는 [[x, y, z], ...]")
    n = len(pts)
    if n < 1: raise ValueError("웨이포인트가 없습니다")
    if n > MAX_WAYPOINTS: raise ValueError(f"웨이포인트 {n} 개: 로봇은 {MAX_WAYPOINTS} 개까지")
    if not all(math.isfinite(v) for p in pts for v in p): raise ValueError("좌표 값이 이상합니다")
    bh = m.get("behaviors") or []
    if not isinstance(bh, list) or len(bh) > n: raise ValueError("behaviors 는 점마다 목록")
    out_b = []
    for i in range(n):
        lst = bh[i] if i < len(bh) and bh[i] else []
        if len(lst) > 16: raise ValueError(f"점 {i}: 액션은 16 개까지")
        row = []
        for b in lst:
            ty = (b or {}).get("type")
            if ty not in CATALOG: raise ValueError(f"점 {i}: 모르는 액션 '{ty}' (가능: {', '.join(CATALOG)})")
            has, dflt, _ = CATALOG[ty]
            p = float(b.get("param", dflt)) if has else 0.0
            if has and not (0.0 < p <= 3600.0): raise ValueError(f"점 {i}: {ty} 시간 {p} 초 — 0 초 넘고 3600 초 이하")
            row.append({"type": ty, "param": p})
        out_b.append(row)
    def edges(key, allowed, dflt):
        v = m.get(key) or []
        if not isinstance(v, list) or len(v) > max(0, n - 1): raise ValueError(f"{key} 는 구간마다 (점 수 − 1 개)")
        v = [x if x is not None else dflt for x in v] + [dflt] * (max(0, n - 1) - len(v))
        bad = [x for x in v if x not in allowed]
        if bad: raise ValueError(f"{key}: 모르는 값 {bad[0]} (가능: {', '.join(allowed)})")
        return v
    laps = int(m.get("laps", 1))
    if not 1 <= laps <= 1000: raise ValueError("반복 횟수 1–1000")
    return {"label": label, "points": [[round(v, 3) for v in p] for p in pts], "behaviors": out_b,
            "modes": edges("modes", MODES, "flat"), "speeds": edges("speeds", SPEEDS, "medium"),
            "laps": laps, "record": bool(m.get("record", False))}


def save_model(root, m, points):
    m = check_model(m, points); m["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    d = mission_dir(root); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{m['label']}.json"); tmp = p + ".tmp"
    json.dump(m, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, p); return p


def delete_model(root, label):
    if not LABEL_RE.fullmatch(label or ""): raise ValueError("미션 이름")
    p = os.path.join(mission_dir(root), f"{label}.json")
    if os.path.exists(p): os.remove(p)


def load_params(root):
    p = os.path.join(mission_dir(root), "params.json")
    return params_with(json.load(open(p)) if os.path.isfile(p) else None)


def _key(p): return (round(p[0], 2), round(p[1], 2), round(p[2], 2))


def fit_to_path(m, points):
    """저장 뒤 경로가 바뀌었으면(점 추가·삭제·이동·역순) 좌표가 같은 점의 액션, 양 끝이 같은 구간의 모드·속도를 옮긴다.
    반환: (새 모델, 그대로인가, 못 옮긴 액션 수)."""
    pts = [[float(v) for v in p[:3]] for p in points]
    if [_key(p) for p in pts] == [_key(p) for p in m["points"]]: return m, True, 0
    act = {}; edge = {}
    for i, p in enumerate(m["points"]):
        if i < len(m["behaviors"]) and m["behaviors"][i]: act[_key(p)] = m["behaviors"][i]
        if i + 1 < len(m["points"]):
            k = (_key(p), _key(m["points"][i + 1])); edge[k] = (m["modes"][i], m["speeds"][i]); edge[(k[1], k[0])] = edge[k]
    keys = [_key(p) for p in pts]
    beh = [act.pop(k, []) for k in keys]
    ms, ss = [], []
    for i in range(len(pts) - 1):
        md, sp = edge.get((keys[i], keys[i + 1]), ("flat", "medium")); ms.append(md); ss.append(sp)
    lost = sum(len(v) for v in act.values())
    return {**m, "points": [[round(v, 3) for v in p] for p in pts], "behaviors": beh, "modes": ms, "speeds": ss}, False, lost


def load_models(root, paths=None):
    """[{모델 + "path_changed", "lost_actions", "orphan"}] — paths = auto_waypoints.load_user_paths(root) 결과 (label → points)."""
    by = {j["label"]: j["points"] for j in (paths or [])}
    out = []
    for f in sorted(glob.glob(os.path.join(mission_dir(root), "*.json"))):
        if os.path.basename(f) == "params.json": continue
        try:
            m = check_model(json.load(open(f))); m["saved_at"] = json.load(open(f)).get("saved_at", "")
        except Exception: continue
        if m["label"] not in by: out.append({**m, "orphan": True, "path_changed": False, "lost_actions": 0}); continue
        m2, same, lost = fit_to_path(m, by[m["label"]])
        out.append({**m2, "orphan": False, "path_changed": not same, "lost_actions": lost, "saved_at": m.get("saved_at", "")})
    return out


def write_missions(out_dir, map_name, root, paths, log=print):
    """세션의 미션 모델 전부 → <out_dir>/<label>.xml (frame = 로봇 맵 이름). 반환: [{"label", "file", "waypoints", ...}]."""
    P = load_params(root); res = []
    for m in load_models(root, paths):
        if m["orphan"]: log(f"미션 '{m['label']}': 같은 이름의 경로가 없어 건너뜀"); continue
        if m["path_changed"]: log(f"주의: 미션 '{m['label']}' — 저장 뒤 경로가 바뀌어 좌표로 다시 맞춤" + (f" (못 옮긴 액션 {m['lost_actions']} 개)" if m["lost_actions"] else ""))
        wps = [{"frame": map_name, "x": p[0], "y": p[1], "behaviors": m["behaviors"][i]} for i, p in enumerate(m["points"])]
        xml = build_xml(m["label"], wps, m["modes"], m["speeds"], m["laps"], m["record"], None, P)
        os.makedirs(out_dir, exist_ok=True)
        f = os.path.join(out_dir, f"{m['label']}.xml"); tmp = f + ".tmp"
        open(tmp, "w", encoding="utf-8").write(xml); os.replace(tmp, f)
        nonflat = sum(1 for x in m["modes"] if x != "flat")
        res.append({"label": m["label"], "file": f"missions/{m['label']}.xml", "waypoints": len(wps),
                    "actions": sum(len(b) for b in m["behaviors"]), "non_flat_segments": nonflat, "laps": m["laps"],
                    "path_changed": m["path_changed"]})
        log(f"미션 missions/{m['label']}.xml: 웨이포인트 {len(wps)}, 액션 {res[-1]['actions']}, 계단·경사 구간 {nonflat}, {m['laps']} 바퀴")
    return res


def reframe_dir(d, old, new):
    """맵 이름을 바꿔 배포할 때: missions/*.xml 의 frame 을 바꾸고 해시를 다시 계산 (GUI 가 '직접 수정됨'으로 보지 않게)."""
    n = 0
    for f in sorted(glob.glob(os.path.join(d, "*.xml"))):
        text = open(f, encoding="utf-8").read()
        if MARKER not in text: continue
        close = text.find("-->", text.find(MARKER)); root_at = text.find("<root", close)
        head, tree = text[:root_at], text[root_at:]
        tree = tree.replace(f'frame="{xml_attr(old)}"', f'frame="{xml_attr(new)}"').replace(f'map="{xml_attr(old)}"', f'map="{xml_attr(new)}"')
        head = head.replace(xml_comment(f'"frame":{json_str(old)}'), xml_comment(f'"frame":{json_str(new)}'))
        head = re.sub(r'"hash":"[0-9a-f]{16}"', f'"hash":"{content_hash(tree)}"', head)
        open(f, "w", encoding="utf-8").write(head + tree); n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reframe", nargs=3, metavar=("DIR", "OLD", "NEW"))
    ap.add_argument("root", nargs="?"); ap.add_argument("name", nargs="?"); ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    if a.reframe:
        print(f"미션 {reframe_dir(*a.reframe)} 개 frame {a.reframe[1]} → {a.reframe[2]}"); sys.exit(0)
    if not (a.root and a.name and a.out): ap.error("<세션 폴더> <맵 이름> <출력 missions 폴더>")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from package import auto_waypoints as AW
    write_missions(a.out, a.name, a.root, AW.load_user_paths(a.root))
