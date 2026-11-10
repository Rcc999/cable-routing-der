// Cable routing simulator: viewer entry point.
//
// For now this only shows a straight, resting cable so we can check that the
// build and the viewer work on every machine. The simulator gets plugged in
// through the per-frame callback below.

#include "Types.h"

#include <polyscope/curve_network.h>
#include <polyscope/polyscope.h>

#include <imgui.h>

#include <vector>

int main()
{
    // A 40 cm cable with 1 cm edges, lying along x.
    const int numNodes = 41;
    const double edgeLength = 0.01;
    const double cableRadius = 0.002;

    MatX3 nodes(numNodes, 3);
    for (int i = 0; i < numNodes; ++i)
        nodes.row(i) = Vec3(i * edgeLength, 0.0, 0.0);

    polyscope::options::programName = "Cable Routing (DER)";
    polyscope::options::automaticallyComputeSceneExtents = true;
    polyscope::init();
    polyscope::view::upDir = polyscope::UpDir::ZUp;

    auto* cable = polyscope::registerCurveNetworkLine("cable", nodes);
    cable->setRadius(cableRadius, false);
    cable->setColor({0.85, 0.45, 0.15});

    polyscope::state::userCallback = [&]()
    {
        ImGui::Text("Nodes: %d   Edges: %d", numNodes, numNodes - 1);
        ImGui::Text("Simulator not connected yet.");
    };

    polyscope::show();
    return 0;
}
