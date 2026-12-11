// mission_bt.py 가 만든 미션 XML 을 로봇 버전 BehaviorTree.CPP + 미션 플러그인의 '진짜' providedPorts 로 파싱하고 끝까지 tick 한다
// (노드 동작은 가짜 = 항상 성공, 입력 포트 값은 선언 타입으로 변환해 봄). 플러그인 쪽 노드 이름·포트가 바뀌면 여기서 걸린다.
// 빌드 (로봇과 같은 버전으로 빌드된 raisin 워크스페이스 WS 의 install 을 씀 — 그 워크스페이스 안에서 빌드하지 말 것):
//   g++ -std=c++20 -O1 -I$WS/install/include mission_bt_validate.cpp -o /tmp/mission_validate -L$WS/install/lib \
//       -lbehaviortree_cpp -l:libraisin_behavior_tree_plugin.so -Wl,--allow-shlib-undefined
// 실행 (플러그인 .so 가 opencv 를 물고 있어 raisin 이미지 안에서):
//   docker run --rm --network none -v /tmp:/tmp -v $WS:$WS:ro -e LD_LIBRARY_PATH=$WS/install/lib raisin-novnc:<tag> /tmp/mission_validate <xml>...
#include <behaviortree_cpp/bt_factory.h>
#include <fstream>
#include <iostream>
#include <sstream>
namespace raisin { namespace plugin {
#define DECL(N) struct N { static BT::PortsList providedPorts(); };
DECL(ListenTo) DECL(NavigateTo) DECL(SetCostmapLayer) DECL(SetPlanner) DECL(LoadController) DECL(SetSpeed) DECL(Rotate)
DECL(CaptureImage) DECL(TransitionToState) DECL(RecorderCommand) DECL(Dock) DECL(LocalizeOnMap) DECL(TriggerService)
}}
struct Fake : BT::SyncActionNode {
  Fake(const std::string& n, const BT::NodeConfig& c) : BT::SyncActionNode(n, c) {}
  BT::NodeStatus tick() override {
    // 선언된 입력 포트를 그 타입으로 읽어 본다 (숫자·bool 변환이 되는지)
    for (const auto& [k, info] : config().manifest->ports) {
      if (info.direction() != BT::PortDirection::INPUT) continue;
      auto raw = getInput<std::string>(k); if (!raw) continue;
      try { info.converter()(raw.value()); } catch (const std::exception& e) { std::cerr << "port " << name() << "." << k << "=" << raw.value() << ": " << e.what() << "\n"; throw; }
    }
    if (name() == "dock") setOutput("outcome", std::string("ok"));
    calls.push_back(registrationName() + (name() != registrationName() ? ":" + name() : ""));
    return BT::NodeStatus::SUCCESS;
  }
  static inline std::vector<std::string> calls;
};
template <class T> void reg(BT::BehaviorTreeFactory& f, const std::string& id) {
  BT::TreeNodeManifest m; m.type = BT::NodeType::ACTION; m.registration_ID = id; m.ports = T::providedPorts();
  f.registerBuilder(m, [](const std::string& n, const BT::NodeConfig& c) { return std::make_unique<Fake>(n, c); });
}
int main(int argc, char** argv) {
  using namespace raisin::plugin; int bad = 0;
  for (int a = 1; a < argc; ++a) {
    BT::BehaviorTreeFactory f;
    reg<ListenTo>(f, "ListenTo"); reg<NavigateTo>(f, "NavigateTo"); reg<SetCostmapLayer>(f, "SetCostmapLayer"); reg<SetPlanner>(f, "SetPlanner");
    reg<LoadController>(f, "LoadController"); reg<SetSpeed>(f, "SetSpeed"); reg<Rotate>(f, "Rotate"); reg<CaptureImage>(f, "CaptureImage");
    reg<TransitionToState>(f, "TransitionToState"); reg<RecorderCommand>(f, "StartRecording"); reg<RecorderCommand>(f, "StopRecording");
    reg<Dock>(f, "Dock"); reg<LocalizeOnMap>(f, "LocalizeOnMap"); reg<TriggerService>(f, "SitDown"); reg<TriggerService>(f, "StandUp");
    std::ifstream in(argv[a]); std::stringstream ss; ss << in.rdbuf(); Fake::calls.clear();
    try {
      f.registerBehaviorTreeFromText(ss.str()); auto t = f.createTree("Mission");
      auto st = t.tickWhileRunning(std::chrono::milliseconds(1));
      std::cout << (st == BT::NodeStatus::SUCCESS ? "OK " : "NOT_SUCCESS ") << argv[a] << "  leaves " << Fake::calls.size() << ":";
      for (size_t i = 0; i < Fake::calls.size() && i < 400; ++i) std::cout << " " << Fake::calls[i];
      std::cout << "\n"; if (st != BT::NodeStatus::SUCCESS) ++bad;
    } catch (const std::exception& e) { std::cout << "FAIL " << argv[a] << ": " << e.what() << "\n"; ++bad; }
  }
  return bad ? 1 : 0;
}
