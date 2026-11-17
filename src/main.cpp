// Viewer: runs a scene and draws it with Polyscope.
// Polyscope calls `callback` once per frame; when playing, each frame does one
// simulation step, so with h = 1/60 s the simulation runs in real time.

#include "Scenes.h"

#include <polyscope/curve_network.h>
#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace
{

SceneSettings settings;
std::unique_ptr<Simulator> sim;
polyscope::CurveNetwork* cable = nullptr;
bool playing = false;
double timeStep = 1.0 / 60.0;

// Send current node positions and edge strains to Polyscope
void updateCable()
{
    cable->updateNodePositions(sim->rod().positions());
    cable->addEdgeScalarQuantity("strain", sim->rod().edgeStrains())->setEnabled(true);
}

// (Re)build the scene with the current settings
void resetScene()
{
    settings.numNodes = std::max(settings.numNodes, 2);
    settings.material.youngsModulus = std::max(settings.material.youngsModulus, 1.0);

    sim = makeHangingChain(settings);
    sim->timeStep = timeStep;

    // Register again since number of nodes may have changed.
    // Drawn 3x thicker than the real cable so it is easy to see.
    cable = polyscope::registerCurveNetworkLine("cable", sim->rod().positions());
    cable->setRadius(3.0 * settings.material.radius, false);
    cable->setColor({0.85, 0.45, 0.15});
    updateCable();

    // Supports: a dark sphere on every node whose position is fixed,
    // and a short grey bar through it to show what the cable hangs from.
    std::vector<Vec3> fixedNodes;
    for (int i = 0; i < sim->rod().numNodes(); ++i)
        if (sim->boundaryConditions().isFixed(Rod::dofX(i)))
            fixedNodes.push_back(sim->rod().position(i));
    polyscope::registerPointCloud("fixed nodes", fixedNodes)
        ->setPointRadius(6.0 * settings.material.radius, false)
        ->setPointColor({0.15, 0.15, 0.15});

    const double barHalf = 0.1 * settings.length;
    std::vector<Vec3> barPoints;
    for (const Vec3& p : fixedNodes)
    {
        barPoints.push_back(p - Vec3(0, barHalf, 0));
        barPoints.push_back(p + Vec3(0, barHalf, 0));
    }
    std::vector<std::array<size_t, 2>> barEdges;
    for (size_t k = 0; k < fixedNodes.size(); ++k)
        barEdges.push_back({2 * k, 2 * k + 1});
    polyscope::registerCurveNetwork("support", barPoints, barEdges)
        ->setRadius(4.0 * settings.material.radius, false)
        ->setColor({0.55, 0.55, 0.55});

    // Frame the camera on the region the chain swings through.
    const float L = static_cast<float>(settings.length);
    polyscope::state::boundingBox = {glm::vec3(-0.3f * L, -0.2f * L, -1.1f * L), glm::vec3(L, 0.2f * L, 0.1f * L)};
    polyscope::state::lengthScale = 2.0f * L;
    polyscope::view::resetCameraToHomeView();
}

void callback()
{
    // Our own compact window in the top-right corner, sized to its content.
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 10.0f, 10.0f), ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
    ImGui::Begin("Simulation", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PushItemWidth(ImGui::GetFontSize() * 8.0f);

    // Controls
    if (ImGui::Button(playing ? "Pause" : "Play"))
        playing = !playing;
    ImGui::SameLine();
    const bool stepOnce = ImGui::Button("Step");
    ImGui::SameLine();
    if (ImGui::Button("Reset"))
    {
        playing = false;
        resetScene();
    }

    const double hMin = 1e-4, hMax = 1.0;
    if (ImGui::SliderScalar("h [s]", ImGuiDataType_Double, &timeStep, &hMin, &hMax, "%.4f",
                            ImGuiSliderFlags_Logarithmic))
        sim->timeStep = timeStep;

    ImGui::SeparatorText("Applied on Reset");
    ImGui::InputDouble("E [Pa]", &settings.material.youngsModulus, 0.0, 0.0, "%.2e");
    ImGui::SliderInt("nodes", &settings.numNodes, 2, 200);

    // Simulate
    if (playing || stepOnce)
    {
        sim->step();
        updateCable();
    }

    // Readout
    const StepReport& report = sim->lastReport();
    const double kinetic = sim->kineticEnergy();
    const double gravity = sim->gravitationalEnergy();
    const double elastic = sim->elasticEnergy();

    ImGui::SeparatorText("State");
    ImGui::Text("time            %.3f s", sim->time());
    ImGui::Text("Newton          %d iterations, %s", report.iterations, report.converged ? "converged" : "NOT converged");
    ImGui::Text("leftover force  %.2e N", report.gradientNorm);
    ImGui::Text("max strain      %.2e", sim->rod().edgeStrains().cwiseAbs().maxCoeff());
    ImGui::SeparatorText("Energy [J]");
    ImGui::Text("kinetic         %+.4e", kinetic);
    ImGui::Text("gravity         %+.4e", gravity);
    ImGui::Text("elastic         %+.4e", elastic);
    ImGui::Text("total           %+.4e", kinetic + gravity + elastic);

    ImGui::PopItemWidth();
    ImGui::End();
}

}  // namespace

int main()
{
    polyscope::options::programName = "Cable Routing (DER)";
    polyscope::options::automaticallyComputeSceneExtents = false;  // we frame the camera ourselves
    polyscope::options::openImGuiWindowForUserCallback = false;    // callback opens its own compact window
    polyscope::init();
    polyscope::view::upDir = polyscope::UpDir::ZUp;

    resetScene();
    polyscope::state::userCallback = callback;
    polyscope::show();
    return 0;
}
