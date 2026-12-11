#!/usr/bin/env bash
# mission_bt.py 가 로봇 GUI Mission 도구와 바이트 단위로 같은 XML 을 내는지 검사.
# GUI 소스(raisin_gui_map_window_mission.cpp)에서 buildMissionXml 과 도우미를 그대로 떼어 작은 프로그램으로 컴파일하고,
# 무작위 미션 모델 N 개를 양쪽에 넣어 비교한다. GUI 쪽 함수가 바뀌면 여기서 바로 드러난다.
# 사용: scripts/package/mission_bt_golden.sh <raisin_gui_map_window_mission.cpp> [N=300]   (g++ ≥ 10, nlohmann/json 헤더 필요)
set -euo pipefail
SRC="$1"; N="${2:-300}"; HERE="$(cd "$(dirname "$0")" && pwd)"; W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
{ cat <<'H'
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
typedef unsigned int ImU32;
#define IM_COL32(r,g,b,a) ((ImU32)(((ImU32)(a)<<24)|((ImU32)(b)<<16)|((ImU32)(g)<<8)|((ImU32)(r))))
namespace raisin_interfaces { namespace msg { struct Waypoint { std::string frame; double x=0, y=0; }; } }
namespace raisin {
struct mapWindow {
  struct MissionBehavior { std::string type; double param = 0.0; };
  std::mutex panelWaypointsMutex_;
  std::vector<raisin_interfaces::msg::Waypoint> panelWaypoints_;
  std::vector<std::vector<MissionBehavior>> missionBehaviors_;
  std::vector<std::string> missionEdgeModes_, missionEdgeSpeeds_;
  int missionLaps_ = 1; bool missionRecordOnRun_ = false; bool missionHasHome_ = false;
  double missionHomeX_ = 0.0, missionHomeY_ = 0.0, missionHomeYaw_ = 0.0;
  std::string missionListenNavigation_, missionListenMission_, missionControllerFlat_, missionControllerStair_, missionControllerRamp_;
  std::string missionPlannerFlat_, missionPlannerStair_, missionPlannerRamp_, missionCostmapLayer_;
  double missionSpeedSlowMps_, missionSpeedMediumMps_, missionSpeedFastMps_;
  int missionControllerRetryAttempts_;
  double missionRotateYawRate_, missionNavigateTimeoutS_, missionDockTimeoutS_, missionLocalizeTimeoutS_, missionUndockTimeoutS_, missionReadyTimeoutS_;
  double missionMpsOf(const std::string& key) const;
  const std::string& missionControllerOf(const std::string& key) const;
  const std::string& missionPlannerOf(const std::string& key) const;
  std::string buildMissionXml(const std::string& name) const;
};
}
H
echo "namespace raisin {"
sed -n '/^namespace$/,$p' "$SRC" | sed -n '1,/^bool mapWindow::saveMission/p' | sed '$d'
echo "}"
cat <<'H'
int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    auto j = nlohmann::json::parse(line); raisin::mapWindow w; auto& P = j["params"];
    w.missionListenNavigation_ = P["listen_navigation"]; w.missionListenMission_ = P["listen_mission"];
    w.missionControllerFlat_ = P["controller_flat"]; w.missionControllerStair_ = P["controller_stair"]; w.missionControllerRamp_ = P["controller_ramp"];
    w.missionPlannerFlat_ = P["planner_flat"]; w.missionPlannerStair_ = P["planner_stair"]; w.missionPlannerRamp_ = P["planner_ramp"];
    w.missionCostmapLayer_ = P["costmap_layer"]; w.missionSpeedSlowMps_ = P["speed_slow_mps"]; w.missionSpeedMediumMps_ = P["speed_medium_mps"];
    w.missionSpeedFastMps_ = P["speed_fast_mps"]; w.missionControllerRetryAttempts_ = P["controller_retry_attempts"];
    w.missionRotateYawRate_ = P["rotate_yaw_rate"]; w.missionNavigateTimeoutS_ = P["navigate_timeout_s"]; w.missionDockTimeoutS_ = P["dock_timeout_s"];
    w.missionLocalizeTimeoutS_ = P["localize_timeout_s"]; w.missionUndockTimeoutS_ = P["undock_timeout_s"]; w.missionReadyTimeoutS_ = P["ready_timeout_s"];
    for (const auto& p : j["waypoints"]) {
      raisin_interfaces::msg::Waypoint wp; wp.frame = p["frame"]; wp.x = p["x"]; wp.y = p["y"]; w.panelWaypoints_.push_back(wp);
      std::vector<raisin::mapWindow::MissionBehavior> bs;
      for (const auto& b : p["behaviors"]) bs.push_back({b["type"].get<std::string>(), b["param"].get<double>()});
      w.missionBehaviors_.push_back(bs);
    }
    for (const auto& m : j["modes"]) w.missionEdgeModes_.push_back(m);
    for (const auto& m : j["speeds"]) w.missionEdgeSpeeds_.push_back(m);
    w.missionLaps_ = j["laps"]; w.missionRecordOnRun_ = j["record"];
    if (!j["home"].is_null()) { w.missionHasHome_ = true; w.missionHomeX_ = j["home"]["x"]; w.missionHomeY_ = j["home"]["y"]; w.missionHomeYaw_ = j["home"]["yaw"]; }
    std::string x = w.buildMissionXml(j["name"]);
    std::cout << x.size() << "\n" << x;
  }
}
H
} > "$W/golden.cpp"
NJ="$(dirname "$(dirname "$(find /usr/include /usr/local/include -name json.hpp -path '*nlohmann*' 2>/dev/null | head -1)")")"
g++ -std=c++20 -O1 -I"$NJ" "$W/golden.cpp" -o "$W/golden"
python3 "$HERE/mission_bt_check.py" "$W/golden" "$N"
