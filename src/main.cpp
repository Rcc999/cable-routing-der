// Viewer: runs a scene and draws it with Polyscope.
// Polyscope calls `callback` once per frame; when playing, each frame does one
// simulation step, so with h = 1/60 s the simulation runs in real time.

#include "Frames.h"
#include "Scenes.h"

#include <polyscope/curve_network.h>
#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

const char* sceneNames[] = {"Hanging cable",      "Cantilever",    "Twist buckling",
                            "Single-peg routing", "Harness board", "Material comparison (3x)"};
const char* plasticityNames[] = {"Elastic", "Semi-plastic", "Plastic"};

struct SimView
{
    std::string label;
    PlasticityPreset preset = PlasticityPreset::Elastic;
    glm::vec3 color{0.85f, 0.45f, 0.15f};
    std::unique_ptr<Simulator> sim;
    polyscope::CurveNetwork* cable = nullptr;
    polyscope::CurveNetworkEdgeScalarQuantity* strainColors = nullptr;
    polyscope::CurveNetworkNodeScalarQuantity* twistColors = nullptr;
    polyscope::CurveNetworkNodeScalarQuantity* restCurvColors = nullptr;
    polyscope::CurveNetworkEdgeVectorQuantity* frameVectors = nullptr;
    polyscope::PointCloud* gripperCloud = nullptr;
    bool ghostCaptured = false;
    MatX3 routedPositions;
};

int sceneIndex = 4;  // default to Harness board
SceneSettings settings;
bool overlayComparison = false;  // Material comparison: false = side-by-side, true = overlaid on one board
std::vector<SimView> views;
bool playing = false;
double timeStep = 1.0 / 60.0;

// Append an oriented box spanning [f0, f1] x [w0, w1] x [u0, u1] in local clip frame.
void appendOrientedBox(std::vector<Vec3>& verts, std::vector<std::array<size_t, 3>>& faces, const Vec3& origin,
                       const Vec3& fAxis, const Vec3& wAxis, const Vec3& uAxis, double f0, double f1, double w0,
                       double w1, double u0, double u1)
{
    const size_t base = verts.size();
    for (double f : {f0, f1})
        for (double w : {w0, w1})
            for (double u : {u0, u1})
                verts.push_back(origin + f * fAxis + w * wAxis + u * uAxis);

    const std::array<std::array<size_t, 4>, 6> quads = {{
        {0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3},
    }};
    for (const auto& q : quads)
    {
        faces.push_back({base + q[0], base + q[1], base + q[2]});
        faces.push_back({base + q[0], base + q[2], base + q[3]});
    }
}

// Build a closed cylinder mesh for a peg.
void registerPegMesh(const std::string& name, const Peg& peg, int slices = 32)
{
    const Vec3 axis = peg.axis.normalized();
    const Vec3 u = frames::initialDirector(axis);
    const Vec3 v = axis.cross(u);

    std::vector<Vec3> verts;
    std::vector<std::array<size_t, 3>> faces;

    const Vec3 bottomCenter = peg.center - peg.halfHeight * axis;
    const Vec3 topCenter = peg.center + peg.halfHeight * axis;

    for (int i = 0; i < slices; ++i)
    {
        const double a = 2.0 * std::numbers::pi * i / slices;
        const Vec3 offset = peg.radius * (std::cos(a) * u + std::sin(a) * v);
        verts.push_back(bottomCenter + offset);
    }
    for (int i = 0; i < slices; ++i)
    {
        const double a = 2.0 * std::numbers::pi * i / slices;
        const Vec3 offset = peg.radius * (std::cos(a) * u + std::sin(a) * v);
        verts.push_back(topCenter + offset);
    }
    const size_t bottomIdx = verts.size();
    verts.push_back(bottomCenter);
    const size_t topIdx = verts.size();
    verts.push_back(topCenter);

    for (int i = 0; i < slices; ++i)
    {
        const size_t next = (i + 1) % slices;
        const size_t b0 = i;
        const size_t b1 = next;
        const size_t t0 = slices + i;
        const size_t t1 = slices + next;

        faces.push_back({b0, b1, t1});
        faces.push_back({b0, t1, t0});
        faces.push_back({bottomIdx, b1, b0});
        faces.push_back({topIdx, t0, t1});
    }

    polyscope::registerSurfaceMesh(name, verts, faces)->setSurfaceColor({0.35, 0.42, 0.52});
}

// Build a 3D U-shaped clip mesh matching the analytic left wall, right wall, and base plate.
void registerUClipMesh(const std::string& name, const UClip& clip)
{
    const Vec3 fAxis = clip.forward.normalized();
    const Vec3 uAxis = (clip.openDir - clip.openDir.dot(fAxis) * fAxis).normalized();
    const Vec3 wAxis = uAxis.cross(fAxis).normalized();

    const double fHalf = clip.halfLength + clip.wallRadius;
    const double wInner = 0.5 * clip.innerWidth;
    const double wOuter = wInner + 2.0 * clip.wallRadius;
    const double uTop = clip.height + clip.wallRadius;
    const double uBottom = -2.0 * clip.wallRadius;

    std::vector<Vec3> verts;
    std::vector<std::array<size_t, 3>> faces;

    // Left wall, right wall, and base plate
    appendOrientedBox(verts, faces, clip.center, fAxis, wAxis, uAxis, -fHalf, fHalf, -wOuter, -wInner, 0.0, uTop);
    appendOrientedBox(verts, faces, clip.center, fAxis, wAxis, uAxis, -fHalf, fHalf, wInner, wOuter, 0.0, uTop);
    appendOrientedBox(verts, faces, clip.center, fAxis, wAxis, uAxis, -fHalf, fHalf, -wOuter, wOuter, uBottom, 0.0);

    polyscope::registerSurfaceMesh(name, verts, faces)->setSurfaceColor({0.22, 0.28, 0.36});
}

void registerBoardMesh(const std::string& name, double xMin, double xMax, double yMin, double yMax, double z0)
{
    const double t = 0.008;
    std::vector<Vec3> v = {Vec3(xMin, yMin, z0 - t), Vec3(xMax, yMin, z0 - t), Vec3(xMax, yMax, z0 - t),
                           Vec3(xMin, yMax, z0 - t), Vec3(xMin, yMin, z0),     Vec3(xMax, yMin, z0),
                           Vec3(xMax, yMax, z0),     Vec3(xMin, yMax, z0)};
    const std::vector<std::array<size_t, 4>> faces = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                                                      {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5}};
    polyscope::registerSurfaceMesh(name, v, faces)->setSurfaceColor({0.82, 0.82, 0.80});
}

// Send current node positions, scalar/vector quantities, and gripper markers to Polyscope.
void updateView(SimView& view, size_t viewIdx)
{
    view.cable->updateNodePositions(view.sim->rod().positions());
    view.strainColors->updateData(view.sim->rod().edgeStrains());
    view.twistColors->updateData(view.sim->rod().nodeTwists());
    view.restCurvColors->updateData(view.sim->rod().restCurvatureMagnitudes());
    view.frameVectors->updateData(view.sim->rod().materialDirectors());

    if (view.gripperCloud && !view.sim->grippers().empty())
    {
        std::vector<Vec3> gripperPos;
        bool anyActive = false;
        for (const Gripper& g : view.sim->grippers())
        {
            if (g.isActive(view.sim->time()))
                anyActive = true;
            gripperPos.push_back(view.sim->rod().position(g.node()));
        }
        view.gripperCloud->updatePointPositions(gripperPos);
        view.gripperCloud->setPointColor(anyActive ? glm::vec3(0.15f, 0.55f, 0.85f) : glm::vec3(0.65f, 0.65f, 0.65f));
    }

    // Capture a faint reference ghost right before gripper release so spring-back is immediately visible.
    if (!view.ghostCaptured && !view.sim->grippers().empty())
    {
        const double tRel = view.sim->grippers().front().releaseTime();
        if (std::isfinite(tRel) && view.sim->time() >= tRel - 1.5 * view.sim->timeStep)
        {
            view.ghostCaptured = true;
            view.routedPositions = view.sim->rod().positions();
            if (!(sceneIndex == 5 && overlayComparison && viewIdx > 0))
            {
                const std::string ghostName =
                    (views.size() == 1) ? "routed reference" : ("routed ref (" + view.label + ")");
                auto* ghost = polyscope::registerCurveNetworkLine(ghostName, view.routedPositions);
                ghost->setRadius(1.2 * settings.material.radius, false);
                ghost->setColor({0.45, 0.45, 0.48});
            }
        }
    }
}

void registerSimViewStructures(SimView& view, size_t viewIdx, bool drawObstacles, bool drawPath)
{
    const std::string suffix = (views.size() == 1) ? "" : ("_" + view.label);
    const std::string cableName = (views.size() == 1) ? "cable" : ("cable: " + view.label);

    view.cable = polyscope::registerCurveNetworkLine(cableName, view.sim->rod().positions());
    view.cable->setRadius(3.0 * settings.material.radius, false);
    view.cable->setColor(view.color);

    view.strainColors = view.cable->addEdgeScalarQuantity("strain", view.sim->rod().edgeStrains());
    view.twistColors = view.cable->addNodeScalarQuantity("twist [rad]", view.sim->rod().nodeTwists());
    view.restCurvColors =
        view.cable->addNodeScalarQuantity("rest curvature [1/m]", view.sim->rod().restCurvatureMagnitudes());
    view.frameVectors = view.cable->addEdgeVectorQuantity("material frame m1", view.sim->rod().materialDirectors());
    view.frameVectors->setVectorLengthScale(0.015, false);
    if (sceneIndex == 2)
        view.frameVectors->setEnabled(true);

    if (drawObstacles)
    {
        // Statically fixed nodes (excluding moving gripper nodes).
        std::vector<Vec3> fixedNodes;
        for (int i = 0; i < view.sim->rod().numNodes(); ++i)
        {
            if (!view.sim->boundaryConditions().isFixed(Rod::dofX(i)))
                continue;
            bool isGripper = false;
            for (const Gripper& g : view.sim->grippers())
                if (i == g.node() || i == g.neighborNode())
                    isGripper = true;
            if (!isGripper)
                fixedNodes.push_back(view.sim->rod().position(i));
        }
        if (!fixedNodes.empty())
        {
            polyscope::registerPointCloud("fixed nodes" + suffix, fixedNodes)
                ->setPointRadius(4.5 * settings.material.radius, false)
                ->setPointColor({0.15, 0.15, 0.15});
        }

        const ContactScene& cs = view.sim->contactScene();
        for (size_t p = 0; p < cs.pegs.size(); ++p)
            registerPegMesh("peg" + suffix + "_" + std::to_string(p), cs.pegs[p]);
        for (size_t c = 0; c < cs.clips.size(); ++c)
            registerUClipMesh("uclip" + suffix + "_" + std::to_string(c), cs.clips[c]);
    }

    if (!view.sim->grippers().empty())
    {
        std::vector<Vec3> gripperPos;
        for (const Gripper& g : view.sim->grippers())
            gripperPos.push_back(view.sim->rod().position(g.node()));
        view.gripperCloud = polyscope::registerPointCloud("grippers" + suffix, gripperPos);
        view.gripperCloud->setPointRadius(5.5 * settings.material.radius, false);
        view.gripperCloud->setPointColor({0.15, 0.55, 0.85});

        if (drawPath && view.sim->grippers().front().waypoints().size() >= 2)
        {
            std::vector<Vec3> path;
            for (const GripperWaypoint& wp : view.sim->grippers().front().waypoints())
                path.push_back(wp.position);
            auto* pathNet = polyscope::registerCurveNetworkLine("gripper path" + suffix, path);
            pathNet->setRadius(0.6 * settings.material.radius, false);
            pathNet->setColor({0.25, 0.65, 0.90});
        }
    }

    updateView(view, viewIdx);
}

// (Re)build the scene with the current settings.
void resetScene()
{
    polyscope::removeAllStructures();
    views.clear();

    settings.numNodes = std::max(settings.numNodes, 3);
    settings.material.youngsModulus = std::max(settings.material.youngsModulus, 1.0);

    if (sceneIndex == 5)
    {
        // Three-material comparison: Elastic, Semi-plastic, Plastic side-by-side (or overlaid).
        const std::array<PlasticityPreset, 3> presets = {
            PlasticityPreset::Elastic,
            PlasticityPreset::SemiPlastic,
            PlasticityPreset::Plastic,
        };
        const std::array<glm::vec3, 3> colors = {{
            glm::vec3(0.90f, 0.30f, 0.18f),  // Elastic: orange-red
            glm::vec3(0.92f, 0.68f, 0.15f),  // Semi-plastic: amber
            glm::vec3(0.15f, 0.68f, 0.55f),  // Plastic: teal-green
        }};
        const double ySpacing = overlayComparison ? 0.0 : 0.42;

        for (size_t k = 0; k < 3; ++k)
        {
            SceneSettings s = settings;
            s.plasticityPreset = presets[k];
            SimView v;
            v.label = plasticityPresetName(presets[k]);
            v.preset = presets[k];
            v.color = colors[k];
            v.sim = makeHarnessBoard(s, Vec3(0.0, k * ySpacing, 0.0));
            v.sim->timeStep = timeStep;
            views.push_back(std::move(v));
        }

        const double yMaxBoard = overlayComparison ? 0.36 : (2.0 * ySpacing + 0.36);
        registerBoardMesh("board", -0.08, 0.64, -0.08, yMaxBoard, 0.0);

        for (size_t k = 0; k < views.size(); ++k)
        {
            const bool drawObs = !overlayComparison || (k == 0);
            const bool drawPath = (k == 0);
            registerSimViewStructures(views[k], k, drawObs, drawPath);
        }

        if (overlayComparison)
        {
            polyscope::state::boundingBox = {glm::vec3(-0.08f, -0.08f, -0.05f), glm::vec3(0.64f, 0.36f, 0.20f)};
            polyscope::state::lengthScale = 0.8f;
            const glm::vec3 center(0.24f, 0.14f, 0.02f);
            polyscope::view::lookAt(center + glm::vec3(0.0f, -0.45f, 0.62f), center);
        }
        else
        {
            polyscope::state::boundingBox = {glm::vec3(-0.08f, -0.08f, -0.05f),
                                             glm::vec3(0.64f, static_cast<float>(yMaxBoard), 0.25f)};
            polyscope::state::lengthScale = 1.4f;
            const glm::vec3 center(0.24f, static_cast<float>(ySpacing + 0.14), 0.02f);
            polyscope::view::lookAt(center + glm::vec3(0.55f, -0.35f, 0.95f), center);
        }
        return;
    }

    // Single-simulator scenes (0..4)
    SimView v;
    v.label = "cable";
    v.preset = settings.plasticityPreset;
    switch (sceneIndex)
    {
    case 0:
        v.sim = makeHangingChain(settings);
        break;
    case 1:
        v.sim = makeCantilever(settings);
        break;
    case 2:
        v.sim = makeTwistBuckling(settings);
        break;
    case 3:
        v.sim = makeSinglePegRouting(settings);
        break;
    case 4:
    default:
        v.sim = makeHarnessBoard(settings);
        break;
    }
    v.sim->timeStep = timeStep;
    views.push_back(std::move(v));

    if (sceneIndex == 1)
    {
        const double s = 0.1 * settings.length;
        const double t = 0.02 * settings.length;
        std::vector<Vec3> verts;
        for (double x : {-t, 0.0})
            for (double y : {-s, s})
                for (double z : {-s, s})
                    verts.push_back(Vec3(x, y, z));
        const std::vector<std::array<size_t, 4>> faces = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                                                          {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
        polyscope::registerSurfaceMesh("wall", verts, faces)->setSurfaceColor({0.55, 0.55, 0.55});
    }

    const ContactScene& cs = views[0].sim->contactScene();
    if (cs.board.enabled)
    {
        if (sceneIndex == 4)
        {
            registerBoardMesh("board", -0.08, 0.64, -0.08, 0.36, cs.board.z);
        }
        else
        {
            const double L = settings.length;
            registerBoardMesh("board", -0.15 * L, 1.15 * L, -0.35 * L, 0.65 * L, cs.board.z);
        }
    }

    registerSimViewStructures(views[0], 0, /*drawObstacles=*/true, /*drawPath=*/(sceneIndex == 3 || sceneIndex == 4));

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
    else if (sceneIndex == 3)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.2f * L, -0.4f * L, -0.05f * L),
                                         glm::vec3(1.2f * L, 0.7f * L, 0.3f * L)};
        polyscope::state::lengthScale = 1.5f * L;
        const glm::vec3 center(0.45f * L, 0.12f * L, 0.02f * L);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -1.1f * L, 1.35f * L), center);
    }
    else if (sceneIndex == 4)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.08f, -0.08f, -0.05f), glm::vec3(0.64f, 0.36f, 0.20f)};
        polyscope::state::lengthScale = 0.8f;
        const glm::vec3 center(0.24f, 0.14f, 0.02f);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -0.45f, 0.62f), center);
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
    {
        for (SimView& v : views)
            v.sim->timeStep = timeStep;
    }

    ImGui::SeparatorText("Applied on Reset");
    ImGui::InputDouble("E [Pa]", &settings.material.youngsModulus, 0.0, 0.0, "%.2e");
    if (sceneIndex <= 3)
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
    if (sceneIndex == 3)
    {
        const double wMin = 60.0, wMax = 270.0;
        ImGui::SliderScalar("wrap [deg]", ImGuiDataType_Double, &settings.wrapDegrees, &wMin, &wMax, "%.0f");
    }
    if (sceneIndex >= 3)
    {
        const double muMin = 0.0, muMax = 1.0;
        ImGui::SliderScalar("peg mu", ImGuiDataType_Double, &settings.pegFriction, &muMin, &muMax, "%.2f");
        if (sceneIndex >= 4)
            ImGui::SliderScalar("clip mu", ImGuiDataType_Double, &settings.clipFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("board mu", ImGuiDataType_Double, &settings.boardFriction, &muMin, &muMax, "%.2f");
    }
    if (sceneIndex == 3 || sceneIndex == 4)
    {
        int presetIdx = static_cast<int>(settings.plasticityPreset);
        if (ImGui::Combo("plasticity", &presetIdx, plasticityNames, IM_ARRAYSIZE(plasticityNames)))
            settings.plasticityPreset = static_cast<PlasticityPreset>(presetIdx);
    }
    if (sceneIndex == 3)
        ImGui::Checkbox("release after wrap", &settings.releaseAfterWrap);
    if (sceneIndex == 5)
        ImGui::Checkbox("overlay on one board", &overlayComparison);

    if (playing || stepOnce)
    {
        for (size_t k = 0; k < views.size(); ++k)
        {
            views[k].sim->step();
            updateView(views[k], k);
        }
    }

    if (sceneIndex == 5 && views.size() == 3)
    {
        const double t = views[0].sim->time();
        ImGui::SeparatorText("Comparison");
        ImGui::Text("time            %.3f s  (%s)", t,
                    t < kHarnessBoardReleaseTime ? "routing / holding" : "RELEASED");
        for (const SimView& v : views)
        {
            double springMm = 0.0;
            if (v.ghostCaptured)
            {
                const MatX3 pos = v.sim->rod().positions();
                for (int i = 0; i < v.sim->rod().numNodes(); ++i)
                    springMm += (pos.row(i) - v.routedPositions.row(i)).norm();
                springMm = 1000.0 * springMm / v.sim->rod().numNodes();
            }
            int inClip = 0;
            if (!v.sim->contactScene().clips.empty())
            {
                for (int i = 0; i < v.sim->rod().numNodes(); ++i)
                    if (contact::isPointInsideUClip(v.sim->rod().position(i), v.sim->contactScene().clips.front()))
                        ++inClip;
            }
            const double penPct = 100.0 * v.sim->maxPegPenetration() / v.sim->rod().material().radius;
            ImGui::Text("%-12s  spring %.1f mm | clip %s | pen %.1f%%", v.label.c_str(), springMm,
                        inClip >= 2 ? "IN " : "OUT", penPct);
        }
        ImGui::PopItemWidth();
        ImGui::End();
        return;
    }

    const Simulator& sim = *views[0].sim;
    const StepReport& report = sim.lastReport();
    const double kinetic = sim.kineticEnergy();
    const double gravity = sim.gravitationalEnergy();
    const double stretch = sim.stretchEnergy();
    const double bend = sim.bendEnergy();
    const double twist = sim.twistEnergy();
    const double contact = sim.contactEnergy();
    const double friction = sim.frictionEnergy();

    ImGui::SeparatorText("State");
    ImGui::Text("time            %.3f s", sim.time());
    if (!sim.grippers().empty() && std::isfinite(sim.grippers().front().releaseTime()))
    {
        const bool active = sim.grippers().front().isActive(sim.time());
        ImGui::Text("gripper         %s (t_rel = %.1f s)", active ? "GRIPPING" : "RELEASED",
                    sim.grippers().front().releaseTime());
    }
    if (sim.time() == 0.0)
        ImGui::Text("Newton          not started");
    else
        ImGui::Text("Newton          %d iter, %s", report.iterations, report.converged ? "converged" : "NOT converged");
    ImGui::Text("leftover force  %.2e N", report.gradientNorm);
    ImGui::Text("max strain      %.2e", sim.rod().edgeStrains().cwiseAbs().maxCoeff());
    if (!sim.contactScene().pegs.empty())
    {
        const double penRatio = 100.0 * sim.maxPegPenetration() / sim.rod().material().radius;
        ImGui::Text("peg pen         %.2f %% of r", penRatio);
    }
    if (!sim.contactScene().clips.empty())
    {
        int inClip = 0;
        for (int i = 0; i < sim.rod().numNodes(); ++i)
            if (contact::isPointInsideUClip(sim.rod().position(i), sim.contactScene().clips.front()))
                ++inClip;
        ImGui::Text("U-clip          %s (%d nodes)", inClip >= 2 ? "SEATED" : "open", inClip);
    }
    if (sim.contactScene().hasFriction())
        ImGui::Text("fric contacts   %d", sim.activeFrictionContacts());
    if (sim.plasticity.enabled)
        ImGui::Text("max kappa_bar   %.1f 1/m", sim.rod().restCurvatureMagnitudes().maxCoeff());

    ImGui::SeparatorText("Energy [J]");
    ImGui::Text("kinetic         %+.3e", kinetic);
    ImGui::Text("gravity         %+.3e", gravity);
    ImGui::Text("stretch         %+.3e", stretch);
    ImGui::Text("bend            %+.3e", bend);
    ImGui::Text("twist           %+.3e", twist);
    if (!sim.contactScene().empty())
        ImGui::Text("contact         %+.3e", contact);
    if (sim.contactScene().hasFriction())
        ImGui::Text("friction work   %+.3e", friction);
    ImGui::Text("total           %+.3e", kinetic + gravity + stretch + bend + twist + contact);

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
