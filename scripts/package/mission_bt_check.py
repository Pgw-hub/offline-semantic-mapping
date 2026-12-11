#!/usr/bin/env python3
"""mission_bt_golden.sh 가 부르는 비교기: 무작위 미션 모델 → (GUI 원본 함수, mission_bt.build_xml) 출력이 같은지."""
import json, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from package import mission_bt as MB

def rand_case(r, i):
    n = r.choice([1, 1, 2, 3, 5, 8, 20, 60])
    frame = r.choice(["seoul_office_v5", "kaist_1204", "a--b", 'q"&<>x'])
    num = lambda: r.choice([0.0, -0.0, 1e-7, 123456789.123, -3.14159265, r.uniform(-500, 500), round(r.uniform(-50, 50), 1)])
    wps = [{"frame": frame, "x": num(), "y": num(),
            "behaviors": [{"type": (t := r.choice(list(MB.CATALOG))), "param": r.choice([0.0, 0.5, 5.0, 13.0, 2.25, 1234.5678]) if MB.CATALOG[t][0] else 0.0}
                          for _ in range(r.choice([0, 0, 0, 1, 2, 4]))]} for _ in range(n)]
    ne = max(0, n - 1) if r.random() < 0.85 else r.randint(0, max(0, n - 1))     # 짧은 modes/speeds (옛 파일) 도 섞음
    modes = [r.choice(list(MB.MODES)) for _ in range(ne)]; speeds = [r.choice(list(MB.SPEEDS)) for _ in range(ne if r.random() < 0.8 else r.randint(0, ne))]
    P = dict(MB.DEFAULT_PARAMS)
    if r.random() < 0.3: P.update(controller_stair="vision_high_step", speed_fast_mps=1.7, rotate_yaw_rate=-0.25, controller_retry_attempts=42)
    home = {"x": num(), "y": num(), "yaw": num()} if r.random() < 0.25 else None
    return {"name": r.choice(["m1", "patrol_a", "x--y", f"case{i}"]), "waypoints": wps, "modes": modes, "speeds": speeds,
            "laps": r.choice([1, 1, 2, 5]), "record": r.random() < 0.3, "home": home, "params": P}

def main():
    exe, N = sys.argv[1], int(sys.argv[2]); r = random.Random(20261210)
    cases = [rand_case(r, i) for i in range(N)]
    out = subprocess.run([exe], input="\n".join(json.dumps(c) for c in cases) + "\n", capture_output=True, text=True, check=True).stdout
    pos, bad = 0, 0
    for i, c in enumerate(cases):
        nl = out.index("\n", pos); size = int(out[pos:nl]); gold = out[nl + 1: nl + 1 + size]; pos = nl + 1 + size
        mine = MB.build_xml(c["name"], c["waypoints"], c["modes"], c["speeds"], c["laps"], c["record"], c["home"], c["params"])
        if mine != gold:
            bad += 1
            if bad <= 3:
                k = next(j for j in range(min(len(mine), len(gold))) if mine[j] != gold[j]) if mine[:len(gold)] != gold[:len(mine)] else min(len(mine), len(gold))
                print(f"다름 #{i} @ {k}:\n  GUI : {gold[max(0, k - 60):k + 60]!r}\n  mine: {mine[max(0, k - 60):k + 60]!r}")
    print(f"{N - bad}/{N} 같음"); sys.exit(1 if bad else 0)

if __name__ == "__main__": main()
