// Viewer: runs a scene and draws it with Polyscope.
// Polyscope calls `callback` once per frame; when playing, each frame does one
// simulation step, so with h = 1/60 s the simulation runs in real time.

#include "Scenes.h"

#include <polyscope/curve_network.h>
#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace
{

const char* sceneNames[] = {"Hanging cable", "Cantilever", "Twist buckling"};
int sceneIndex = 0;
SceneSettings settings;
std::unique_ptr<Simulator> sim;
polyscope::CurveNetwork* cable = nullptr;
polyscope::CurveNetworkEdgeScalarQuantity* strainColors = nullptr;
polyscope::CurveNetworkNodeScalarQuantity* twistColors = nullptr;
polyscope::CurveNetworkEdgeVectorQuantity* frameVectors = nullptr;
polyscope::PointCloud* fixedCloud = nullptr;
bool playing = false;
double timeStep = 1.0 / 60.0;

std::vector<Vec3> collectFixedNodes()
{
    std::vector<Vec3> fixedNodes;
    for (int i = 0; i < sim->rod().numNodes(); ++i)
        if (sim->boundaryConditions().isFixed(Rod::dofX(i)))
            fixedNodes.push_back(sim->rod().position(i));
    return fixedNodes;
}

// Send current node positions, strains, twists, and material directors to Polyscope.
void updateCable()
{
    cable->updateNodePositions(sim->rod().positions());
    strainColors->updateData(sim->rod().edgeStrains());
    twistColors->updateData(sim->rod().nodeTwists());
    frameVectors->updateData(sim->rod().materialDirectors());
    if (fixedCloud)
        fixedCloud->updatePointPositions(collectFixedNodes());
}

// Cantilever only: a thin wall block just behind the clamp, in the y-z plane at x = 0.
void drawSupport()
{
    polyscope::removeStructure("wall", false);
    if (sceneIndex != 1)
        return;

    const double s = 0.1 * settings.length;   // half height / width
    const double t = 0.02 * settings.length;  // thickness
    std::vector<Vec3> v;
    for (double x : {-t, 0.0})
        for (double y : {-s, s})
            for (double z : {-s, s})
                v.push_back(Vec3(x, y, z));
    const std::vector<std::array<size_t, 4>> faces = {
        {0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    polyscope::registerSurfaceMesh("wall", v, faces)->setSurfaceColor({0.55, 0.55, 0.55});
}

// (Re)build the scene with the current settings.
void resetScene()
{
    settings.numNodes = std::max(settings.numNodes, 3);
    settings.material.youngsModulus = std::max(settings.material.youngsModulus, 1.0);

    switch (sceneIndex)
    {
    case 0:
        sim = makeHangingChain(settings);
        break;
    case 1:
        sim = makeCantilever(settings);
        break;
    case 2:
    default:
        sim = makeTwistBuckling(settings);
        break;
    }
    sim->timeStep = timeStep;

    // Drawn 3x thicker than the real cable so it is easy to see.
    cable = polyscope::registerCurveNetworkLine("cable", sim->rod().positions());
    cable->setRadius(3.0 * settings.material.radius, false);
    cable->setColor({0.85, 0.45, 0.15});

    // Optional quantities under Structures > cable.
    strainColors = cable->addEdgeScalarQuantity("strain", sim->rod().edgeStrains());
    twistColors = cable->addNodeScalarQuantity("twist [rad]", sim->rod().nodeTwists());
    frameVectors = cable->addEdgeVectorQuantity("material frame m1", sim->rod().materialDirectors());
    frameVectors->setVectorLengthScale(0.015, false);
    if (sceneIndex == 2)
        frameVectors->setEnabled(true);

    fixedCloud = polyscope::registerPointCloud("fixed nodes", collectFixedNodes());
    fixedCloud->setPointRadius(4.0 * settings.material.radius, false);
    fixedCloud->setPointColor({0.15, 0.15, 0.15});

    drawSupport();
    updateCable();

    // Camera framing per scene.
    const float L = static_cast<float>(settings.length);
    if (sceneIndex == 2)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.1f * L, -0.4f * L, -0.4f * L),
                                         glm::vec3(1.1f * L, 0.4f * L, 0.4f * L)};
        polyscope::state::lengthScale = 1.5f * L;
        const glm::vec3 center(0.45f * L, 0.0f, 0.0f);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -1.6f * L, 0.7f * L), center);
    }
    else
    {
        polyscope::state::boundingBox = {glm::vec3(-0.3f * L, -0.2f * L, -1.1f * L),
                                         glm::vec3(L, 0.2f * L, 0.1f * L)};
        polyscope::state::lengthScale = 2.0f * L;
        const glm::vec3 center(0.35f * L, 0.0f, -0.45f * L);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -2.6f * L, 0.0f), center);
    }
}

void callback()
{
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 10.0f, 10.0f), ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
    ImGui::Begin("Simulation", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PushItemWidth(ImGui::GetFontSize() * 8.0f);

    if (ImGui::Combo("scene", &sceneIndex, sceneNames, IM_ARRAYSIZE(sceneNames)))
    {
        playing = false;
        resetScene();
    }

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
    ImGui::SliderInt("nodes", &settings.numNodes, 3, 200);
    if (sceneIndex == 1)
        ImGui::Checkbox("clamp (fix node 1 too)", &settings.clamp);
    if (sceneIndex == 2)
    {
        const double tMin = 0.0, tMax = 6.0;
        ImGui::SliderScalar("twist [turns]", ImGuiDataType_Double, &settings.twistTurns, &tMin, &tMax, "%.2f");
        const double sMin = 0.0, sMax = 0.35;
        ImGui::SliderScalar("slack", ImGuiDataType_Double, &settings.slackFraction, &sMin, &sMax, "%.2f");
    }

    if (playing || stepOnce)
    {
        sim->step();
        updateCable();
    }

    const StepReport& report = sim->lastReport();
    const double kinetic = sim->kineticEnergy();
    const double gravity = sim->gravitationalEnergy();
    const double stretch = sim->stretchEnergy();
    const double bend = sim->bendEnergy();
    const double twist = sim->twistEnergy();

    ImGui::SeparatorText("State");
    ImGui::Text("time            %.3f s", sim->time());
    if (sim->time() == 0.0)
        ImGui::Text("Newton          not started");
    else
        ImGui::Text("Newton          %d iter, %s", report.iterations, report.converged ? "converged" : "NOT converged");
    ImGui::Text("leftover force  %.2e N", report.gradientNorm);
    ImGui::Text("max strain      %.2e", sim->rod().edgeStrains().cwiseAbs().maxCoeff());

    ImGui::SeparatorText("Energy [J]");
    ImGui::Text("kinetic         %+.3e", kinetic);
    ImGui::Text("gravity         %+.3e", gravity);
    ImGui::Text("stretch         %+.3e", stretch);
    ImGui::Text("bend            %+.3e", bend);
    ImGui::Text("twist           %+.3e", twist);
    ImGui::Text("total           %+.3e", kinetic + gravity + stretch + bend + twist);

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
