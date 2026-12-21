// Interactive Polyscope viewer for all cable-routing scenes.
// Polyscope invokes `callback()` once per frame; while playing, each frame advances
// the simulation by one step (real time at h = 1/60 s).

#include "HarnessView.h"
#include "ViewerMeshes.h"
#include "scenes/GripperJaws.h"
#include "scenes/Scenes.h"

#include <polyscope/curve_network.h>
#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace
{

enum class SceneId
{
    Hanging = 0,
    Cantilever,
    TwistBuckling,
    SinglePeg,
    HarnessBoard,
    OverhandKnot,
    RingClip,
    GripperHandover,
    FrankaRouting,
    Count
};

constexpr const char* kSceneNames[] = {
    "Hanging cable", "Cantilever",  "Twist buckling",    "Single-peg routing", "Harness board",
    "Overhand knot", "Ring clip",   "Gripper hand-over", "Franka arm routing",
};
constexpr const char* kSceneSlugs[] = {
    "hanging", "cantilever", "twist", "single_peg", "harness", "knot", "ring_clip", "handover", "franka",
};
constexpr const char* kPlasticityNames[] = {"Elastic", "Semi-plastic", "Plastic"};

static_assert(std::size(kSceneNames) == static_cast<size_t>(SceneId::Count));
static_assert(std::size(kSceneSlugs) == static_cast<size_t>(SceneId::Count));

struct PolyscopeFrankaArm
{
    franka::Pose base;
    franka::Vec7 joints = franka::homeJoints();
    polyscope::CurveNetwork* links = nullptr;
    polyscope::PointCloud* jointCloud = nullptr;
    polyscope::SurfaceMesh* handBody = nullptr;
    std::array<polyscope::SurfaceMesh*, 2> fingers = {nullptr, nullptr};
};

// Viewer state
SceneId activeScene = SceneId::HarnessBoard;
SceneSettings settings;
std::unique_ptr<Simulator> sim;  // used by every scene except HarnessBoard
HarnessView harness;
polyscope::CurveNetwork* cable = nullptr;
polyscope::CurveNetworkEdgeScalarQuantity* strainColors = nullptr;
polyscope::CurveNetworkNodeScalarQuantity* twistColors = nullptr;
polyscope::CurveNetworkNodeScalarQuantity* restCurvColors = nullptr;
polyscope::CurveNetworkEdgeVectorQuantity* frameVectors = nullptr;
polyscope::PointCloud* gripperCloud = nullptr;
std::vector<std::array<polyscope::SurfaceMesh*, 2>> jawMeshes;
std::vector<PolyscopeFrankaArm> frankaArms;
bool playing = false;
bool recordingFrames = false;
int recordedFrameCount = 0;
double timeStep = 1.0 / 60.0;

// Draw cables 3x thicker on simple scenes for readability, and at true radius whenever
// close contact (self-contact, thin wire, robot fingers) must match visually.
bool drawTrueRadius(SceneId scene)
{
    return scene == SceneId::TwistBuckling || scene == SceneId::OverhandKnot || scene == SceneId::RingClip ||
           scene == SceneId::GripperHandover || scene == SceneId::FrankaRouting;
}

void updateJawMeshes()
{
    if (jawMeshes.size() != sim->grippers().size())
        return;

    for (size_t g = 0; g < sim->grippers().size(); ++g)
    {
        const bool drivenByFranka =
            (activeScene == SceneId::FrankaRouting && g == 0) || (activeScene == SceneId::GripperHandover && g < 2);
        if (drivenByFranka)
        {
            jawMeshes[g][0]->setEnabled(false);
            jawMeshes[g][1]->setEnabled(false);
            continue;
        }
        const JawPose pose = jawPose(sim->grippers()[g], sim->time(), sim->rod().material().radius);
        for (int side = 0; side < 2; ++side)
        {
            jawMeshes[g][side]->updateVertexPositions(viewer::boxVertices(pose.centers[side], kJawHalf, pose.axes));
            jawMeshes[g][side]->setEnabled(pose.visible);
        }
    }
}

void updateFrankaMeshes()
{
    if (frankaArms.empty())
        return;

    std::vector<FrankaTarget> targets;
    if (activeScene == SceneId::FrankaRouting)
        targets = {frankaTargetAt(*sim, sim->time())};
    else if (activeScene == SceneId::GripperHandover)
    {
        const auto pair = handoverFrankaTargetsAt(*sim, sim->time());
        targets = {pair[0], pair[1]};
    }
    if (targets.size() != frankaArms.size())
        return;

    const double r = sim->rod().material().radius;
    const Vec3 fingerHalf(0.0085, 0.0032, 0.027);
    for (size_t a = 0; a < frankaArms.size(); ++a)
    {
        PolyscopeFrankaArm& arm = frankaArms[a];
        arm.joints = franka::solveIK(targets[a].tcp, arm.joints, arm.base);
        const auto T = franka::forwardKinematics(arm.joints, arm.base);

        const Vec3 p0 = T[0].block<3, 1>(0, 3);
        const Vec3 p1 = T[1].block<3, 1>(0, 3);
        const Vec3 p3 = T[3].block<3, 1>(0, 3);
        const Vec3 p4 = T[4].block<3, 1>(0, 3);
        const Vec3 p5 = T[5].block<3, 1>(0, 3);
        const Vec3 z5 = T[5].block<3, 1>(0, 2);
        const Vec3 pKnee = p5 - franka::kD5 * z5;
        const Vec3 p7 = T[7].block<3, 1>(0, 3);
        const Vec3 p8 = T[8].block<3, 1>(0, 3);

        arm.links->updateNodePositions(std::vector<Vec3>{p0, p1, p3, p4, pKnee, p5, p7, p8});
        arm.jointCloud->updatePointPositions(std::vector<Vec3>{p1, p4, p5, p7});

        const Vec3 pFlange = T[8].block<3, 1>(0, 3);
        const Vec3 pTcp = T[9].block<3, 1>(0, 3);
        const Mat3 RHand = T[9].block<3, 3>(0, 0);
        const Mat3 axes = RHand.transpose();
        const Vec3 yHand = RHand.col(1);
        const Vec3 zHand = RHand.col(2);

        arm.handBody->updateVertexPositions(
            viewer::boxVertices(pFlange + 0.028 * zHand, Vec3(0.019, 0.056, 0.027), axes));
        for (int side = 0; side < 2; ++side)
        {
            const double sign = (side == 0) ? 1.0 : -1.0;
            const Vec3 center = pTcp - 0.023 * zHand + sign * (r + fingerHalf.y() + targets[a].fingerOpen) * yHand;
            arm.fingers[side]->updateVertexPositions(viewer::boxVertices(center, fingerHalf, axes));
        }
    }
}

void saveCapturedFrame()
{
    if (!recordingFrames)
        return;
    const char* slug = kSceneSlugs[static_cast<int>(activeScene)];
    const std::filesystem::path dir = std::filesystem::path("output") / "capture" / slug;
    std::filesystem::create_directories(dir);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "frame_%06d.png", recordedFrameCount++);
    polyscope::screenshot((dir / buf).string(), false);
}

void updateCable()
{
    cable->updateNodePositions(sim->rod().positions());
    strainColors->updateData(sim->rod().edgeStrains());
    twistColors->updateData(sim->rod().nodeTwists());
    restCurvColors->updateData(sim->rod().restCurvatureMagnitudes());
    frameVectors->updateData(sim->rod().materialDirectors());
    updateJawMeshes();
    updateFrankaMeshes();

    if (gripperCloud && !sim->grippers().empty())
    {
        std::vector<Vec3> gripperPos;
        bool anyActive = false;
        for (const Gripper& g : sim->grippers())
        {
            anyActive = anyActive || g.isActive(sim->time());
            gripperPos.push_back(sim->rod().position(g.node()));
        }
        gripperCloud->updatePointPositions(gripperPos);
        gripperCloud->setPointColor(anyActive ? glm::vec3(0.15f, 0.55f, 0.85f) : glm::vec3(0.65f, 0.65f, 0.65f));
    }
}

void registerPolyscopeFranka(const std::string& tag, const franka::Pose& basePose, const FrankaTarget& initTarget)
{
    PolyscopeFrankaArm arm;
    arm.base = basePose;
    arm.joints = franka::solveIK(initTarget.tcp, franka::homeJoints(), basePose, franka::homeJoints(), 200);
    arm.links = polyscope::registerCurveNetworkLine(tag + "_arm", std::vector<Vec3>(8, basePose.position));
    arm.links->setRadius(0.040, false);
    arm.links->setColor({0.94, 0.95, 0.96});
    arm.jointCloud = polyscope::registerPointCloud(tag + "_joints", std::vector<Vec3>(4, basePose.position));
    arm.jointCloud->setPointRadius(0.054, false);
    arm.jointCloud->setPointColor({0.14, 0.15, 0.17});
    arm.handBody = viewer::addBox(tag + "_hand", Vec3::Zero(), Vec3::Ones(), Mat3::Identity(), {0.92, 0.93, 0.95});
    for (int side = 0; side < 2; ++side)
        arm.fingers[side] = viewer::addBox(tag + "_finger_" + std::to_string(side), Vec3::Zero(), Vec3::Ones(),
                                           Mat3::Identity(), {0.42, 0.46, 0.52});
    frankaArms.push_back(arm);
}

void drawFixtures()
{
    if (activeScene == SceneId::Cantilever)
    {
        const double s = 0.1 * settings.length;
        const double t = 0.02 * settings.length;
        viewer::addBox("wall", Vec3(-0.5 * t, 0.0, 0.0), Vec3(0.5 * t, s, s), Mat3::Identity(), {0.55, 0.55, 0.55});
    }

    const ContactScene& cs = sim->contactScene();
    for (size_t p = 0; p < cs.pegs.size(); ++p)
        viewer::addPeg("peg_" + std::to_string(p), cs.pegs[p]);
    for (size_t k = 0; k < cs.rings.size(); ++k)
        viewer::addRing("ring_" + std::to_string(k), cs.rings[k]);

    if (cs.board.enabled)
    {
        if (activeScene == SceneId::GripperHandover || activeScene == SceneId::FrankaRouting)
        {
            viewer::addBox("board", Vec3(-0.02, -0.01, -0.017), Vec3(0.83, 0.1, 0.017), Mat3::Identity(),
                           {0.90, 0.91, 0.92});
        }
        else
        {
            const double L = settings.length;
            const double t = 0.008;
            viewer::addBox("board", Vec3(0.5 * L, 0.15 * L, cs.board.z - 0.5 * t), Vec3(0.65 * L, 0.5 * L, 0.5 * t),
                           Mat3::Identity(), {0.82, 0.82, 0.80});
        }
    }

    for (size_t c = 0; c < cs.clips.size(); ++c)
    {
        const contact::ClipGeometry clip(cs.clips[c]);
        const std::string prefix = clip.retracts ? "clip_" : "guide_";
        const glm::vec3 color = clip.retracts ? glm::vec3(0.55, 0.60, 0.66) : glm::vec3(0.25, 0.27, 0.30);
        for (size_t k = 0; k < clip.plates.size(); ++k)
        {
            const Vec3 center = clip.center + clip.axes.transpose() * clip.plates[k].center;
            const Vec3 half = clip.plates[k].half + Vec3::Constant(clip.wallRadius);
            viewer::addBox(prefix + std::to_string(c) + "_" + std::to_string(k), center, half, clip.axes, color);
        }
    }

    jawMeshes.clear();
    frankaArms.clear();

    const auto makeHiddenPair = [](const std::string& tag)
    {
        std::array<polyscope::SurfaceMesh*, 2> pair{};
        for (int side = 0; side < 2; ++side)
        {
            pair[side] = viewer::addBox(tag + "_" + std::to_string(side), Vec3::Zero(), Vec3::Constant(1e-4),
                                        Mat3::Identity(), {0.1, 0.1, 0.1});
            pair[side]->setEnabled(false);
        }
        return pair;
    };
    const auto makeTailPair = []
    {
        std::array<polyscope::SurfaceMesh*, 2> pair{};
        for (int side = 0; side < 2; ++side)
            pair[side] = viewer::addBox("tail_f" + std::to_string(side), Vec3::Zero(), Vec3::Ones(), Mat3::Identity(),
                                        {0.16, 0.17, 0.20});
        return pair;
    };

    if (activeScene == SceneId::FrankaRouting)
    {
        registerPolyscopeFranka("franka", franka::defaultHarnessBasePose(), frankaTargetAt(*sim, 0.0));
        jawMeshes.push_back(makeHiddenPair("tip_hidden"));
        jawMeshes.push_back(makeTailPair());
    }
    else if (activeScene == SceneId::GripperHandover)
    {
        const auto bases = handoverFrankaBases();
        const auto targets = handoverFrankaTargetsAt(*sim, 0.0);
        registerPolyscopeFranka("franka_A", bases[0], targets[0]);
        registerPolyscopeFranka("franka_B", bases[1], targets[1]);
        jawMeshes.push_back(makeHiddenPair("armA_hidden"));
        jawMeshes.push_back(makeHiddenPair("armB_hidden"));
        jawMeshes.push_back(makeTailPair());
    }
    else if (!sim->grippers().empty())
    {
        std::vector<Vec3> gripperPos;
        for (const Gripper& g : sim->grippers())
            gripperPos.push_back(sim->rod().position(g.node()));
        gripperCloud = polyscope::registerPointCloud("grippers", gripperPos);
        gripperCloud->setPointRadius((drawTrueRadius(activeScene) ? 3.0 : 5.5) * settings.material.radius, false);
        gripperCloud->setPointColor({0.15, 0.55, 0.85});

        if (activeScene == SceneId::SinglePeg && sim->grippers().front().waypoints().size() >= 2)
        {
            std::vector<Vec3> path;
            for (const GripperWaypoint& wp : sim->grippers().front().waypoints())
                path.push_back(wp.position);
            auto* pathNet = polyscope::registerCurveNetworkLine("gripper path", path);
            pathNet->setRadius(0.6 * settings.material.radius, false);
            pathNet->setColor({0.25, 0.65, 0.90});
        }
    }
}

void frameCamera(SceneId scene)
{
    const float L = static_cast<float>(settings.length);
    switch (scene)
    {
    case SceneId::TwistBuckling:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.1f * L, -0.4f * L, -0.4f * L),
                                         glm::vec3(1.1f * L, 0.4f * L, 0.4f * L)};
        polyscope::state::lengthScale = 1.5f * L;
        const glm::vec3 center(0.45f * L, 0.0f, 0.0f);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -1.6f * L, 0.7f * L), center);
        break;
    }
    case SceneId::SinglePeg:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.2f * L, -0.4f * L, -0.05f * L),
                                         glm::vec3(1.2f * L, 0.7f * L, 0.3f * L)};
        polyscope::state::lengthScale = 1.5f * L;
        const glm::vec3 center(0.45f * L, 0.12f * L, 0.02f * L);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -1.1f * L, 1.35f * L), center);
        break;
    }
    case SceneId::OverhandKnot:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.18f, -0.04f, -0.04f), glm::vec3(0.18f, 0.04f, 0.07f)};
        polyscope::state::lengthScale = 0.4f;
        const glm::vec3 center(0.0f, 0.0f, 0.015f);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -0.30f, 0.08f), center);
        break;
    }
    case SceneId::RingClip:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.08f, -0.08f, -0.28f), glm::vec3(0.08f, 0.08f, 0.02f)};
        polyscope::state::lengthScale = 0.4f;
        const glm::vec3 center(0.0f, 0.0f, -0.11f);
        polyscope::view::lookAt(center + glm::vec3(0.12f, -0.34f, 0.08f), center);
        break;
    }
    case SceneId::GripperHandover:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.35f, -0.25f, -0.05f), glm::vec3(0.85f, 0.65f, 0.75f)};
        polyscope::state::lengthScale = 1.3f;
        polyscope::view::lookAt(glm::vec3(0.25f, -0.96f, 0.96f), glm::vec3(0.25f, 0.08f, 0.14f));
        break;
    }
    case SceneId::FrankaRouting:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.35f, -0.25f, -0.05f), glm::vec3(0.75f, 0.65f, 0.75f)};
        polyscope::state::lengthScale = 1.2f;
        polyscope::view::lookAt(glm::vec3(0.16f, -0.82f, 0.56f), glm::vec3(0.24f, 0.12f, 0.18f));
        break;
    }
    default:
    {
        polyscope::state::boundingBox = {glm::vec3(-0.3f * L, -0.2f * L, -1.1f * L),
                                         glm::vec3(L, 0.2f * L, 0.1f * L)};
        polyscope::state::lengthScale = 2.0f * L;
        const glm::vec3 center(0.35f * L, 0.0f, -0.45f * L);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -2.6f * L, 0.0f), center);
        break;
    }
    }
}

void resetScene()
{
    polyscope::removeAllStructures();
    gripperCloud = nullptr;
    jawMeshes.clear();
    frankaArms.clear();
    recordedFrameCount = 0;

    if (activeScene == SceneId::HarnessBoard)
    {
        harness.build(timeStep);
        return;
    }

    settings.numNodes = std::max(settings.numNodes, 3);
    settings.material.youngsModulus = std::max(settings.material.youngsModulus, 1.0);

    switch (activeScene)
    {
    case SceneId::Hanging:
        sim = makeHangingChain(settings);
        break;
    case SceneId::Cantilever:
        sim = makeCantilever(settings);
        break;
    case SceneId::TwistBuckling:
        sim = makeTwistBuckling(settings);
        break;
    case SceneId::OverhandKnot:
        sim = makeOverhandKnot(settings);
        break;
    case SceneId::RingClip:
        sim = makeRingClip(settings);
        break;
    case SceneId::GripperHandover:
        sim = makeGripperHandover(settings);
        break;
    case SceneId::FrankaRouting:
        sim = makeFrankaRouting(settings);
        break;
    case SceneId::SinglePeg:
    default:
        sim = makeSinglePegRouting(settings);
        break;
    }
    sim->timeStep = timeStep;

    cable = polyscope::registerCurveNetworkLine("cable", sim->rod().positions());
    cable->setRadius((drawTrueRadius(activeScene) ? 1.0 : 3.0) * settings.material.radius, false);
    cable->setColor({0.85, 0.45, 0.15});

    // Optional scalar/vector overlays under Structures > cable.
    strainColors = cable->addEdgeScalarQuantity("strain", sim->rod().edgeStrains());
    twistColors = cable->addNodeScalarQuantity("twist [rad]", sim->rod().nodeTwists());
    restCurvColors = cable->addNodeScalarQuantity("rest curvature [1/m]", sim->rod().restCurvatureMagnitudes());
    frameVectors = cable->addEdgeVectorQuantity("material frame m1", sim->rod().materialDirectors());
    frameVectors->setVectorLengthScale(0.015, false);
    frameVectors->setEnabled(activeScene == SceneId::TwistBuckling);

    // Dark spheres on statically fixed nodes (excluding moving gripper nodes).
    std::vector<Vec3> fixedNodes;
    for (int i = 0; i < sim->rod().numNodes(); ++i)
    {
        if (!sim->boundaryConditions().isFixed(Rod::dofX(i)))
            continue;
        bool isGripper = false;
        for (const Gripper& g : sim->grippers())
            if (i == g.node() || i == g.neighborNode())
                isGripper = true;
        if (!isGripper)
            fixedNodes.push_back(sim->rod().position(i));
    }
    if (!fixedNodes.empty())
        polyscope::registerPointCloud("fixed nodes", fixedNodes)
            ->setPointRadius(4.5 * settings.material.radius, false)
            ->setPointColor({0.15, 0.15, 0.15});

    drawFixtures();
    updateCable();
    frameCamera(activeScene);
}

void drawSceneControls()
{
    ImGui::InputDouble("E [Pa]", &settings.material.youngsModulus, 0.0, 0.0, "%.2e");

    const bool configurableNodes = activeScene != SceneId::OverhandKnot && activeScene != SceneId::RingClip &&
                                   activeScene != SceneId::GripperHandover && activeScene != SceneId::FrankaRouting;
    if (configurableNodes)
        ImGui::SliderInt("nodes", &settings.numNodes, 3, 200);

    if (activeScene == SceneId::Cantilever)
        ImGui::Checkbox("clamp (fix node 1 too)", &settings.clamp);

    if (activeScene == SceneId::TwistBuckling || activeScene == SceneId::OverhandKnot)
    {
        ImGui::Checkbox("self-contact", &settings.selfContact);
        const double muMin = 0.0, muMax = 0.5;
        ImGui::SliderScalar("self mu", ImGuiDataType_Double, &settings.selfFriction, &muMin, &muMax, "%.2f");
    }

    if (activeScene == SceneId::OverhandKnot)
    {
        if (ImGui::Button("Self-contact ON"))
        {
            settings.selfContact = true;
            playing = false;
            resetScene();
        }
        ImGui::SameLine();
        if (ImGui::Button("OFF (unties)"))
        {
            settings.selfContact = false;
            playing = false;
            resetScene();
        }
    }

    if (activeScene == SceneId::RingClip)
    {
        const double muMin = 0.0, muMax = 1.0;
        ImGui::SliderScalar("ring mu", ImGuiDataType_Double, &settings.ringFriction, &muMin, &muMax, "%.2f");
        if (ImGui::Button("Hold (mu=0.5)"))
        {
            settings.ringFriction = 0.50;
            playing = false;
            resetScene();
        }
        ImGui::SameLine();
        if (ImGui::Button("Slip (mu=0.1)"))
        {
            settings.ringFriction = 0.10;
            playing = false;
            resetScene();
        }
    }

    if (activeScene == SceneId::TwistBuckling)
    {
        const double tMin = 0.0, tMax = 6.0;
        ImGui::SliderScalar("twist [turns]", ImGuiDataType_Double, &settings.twistTurns, &tMin, &tMax, "%.2f");
        const double sMin = 0.0, sMax = 0.35;
        ImGui::SliderScalar("slack", ImGuiDataType_Double, &settings.slackFraction, &sMin, &sMax, "%.2f");
        if (ImGui::Button("Default"))
        {
            settings.numNodes = 41;
            settings.twistTurns = 3.5;
            settings.slackFraction = 0.15;
            playing = false;
            resetScene();
        }
        ImGui::SameLine();
        if (ImGui::Button("6-turn loop"))
        {
            settings.numNodes = 100;
            settings.twistTurns = 6.0;
            settings.slackFraction = 0.35;
            settings.selfContact = true;
            playing = false;
            resetScene();
        }
    }

    if (activeScene == SceneId::GripperHandover || activeScene == SceneId::FrankaRouting)
    {
        const double muMin = 0.0, muMax = 0.5;
        ImGui::SliderScalar("peg mu", ImGuiDataType_Double, &settings.pegFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("clip mu", ImGuiDataType_Double, &settings.clipFriction, &muMin, &muMax, "%.2f");
        int presetIdx = static_cast<int>(settings.plasticityPreset);
        if (ImGui::Combo("plasticity", &presetIdx, kPlasticityNames, IM_ARRAYSIZE(kPlasticityNames)))
            settings.plasticityPreset = static_cast<PlasticityPreset>(presetIdx);
    }

    if (activeScene == SceneId::SinglePeg)
    {
        const double wMin = 60.0, wMax = 270.0;
        ImGui::SliderScalar("wrap [deg]", ImGuiDataType_Double, &settings.wrapDegrees, &wMin, &wMax, "%.0f");
        const double muMin = 0.0, muMax = 1.0;
        ImGui::SliderScalar("peg mu", ImGuiDataType_Double, &settings.pegFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("board mu", ImGuiDataType_Double, &settings.boardFriction, &muMin, &muMax, "%.2f");
        int presetIdx = static_cast<int>(settings.plasticityPreset);
        if (ImGui::Combo("plasticity", &presetIdx, kPlasticityNames, IM_ARRAYSIZE(kPlasticityNames)))
            settings.plasticityPreset = static_cast<PlasticityPreset>(presetIdx);
        ImGui::Checkbox("release after wrap", &settings.releaseAfterWrap);
    }
}

void drawSceneState()
{
    const StepReport& report = sim->lastReport();
    const double kinetic = sim->kineticEnergy();
    const double gravity = sim->gravitationalEnergy();
    const double stretch = sim->stretchEnergy();
    const double bend = sim->bendEnergy();
    const double twist = sim->twistEnergy();
    const double contact = sim->contactEnergy();
    const double friction = sim->frictionEnergy();

    ImGui::SeparatorText("State");
    ImGui::Text("time            %.3f s", sim->time());

    if (activeScene == SceneId::GripperHandover)
    {
        const double t = sim->time();
        const char* phase = "Arm A threading Pegs 1 & 2";
        if (t >= kHandoverTimeline.released)
            phase = "Released — held by pegs & clip";
        else if (t >= kHandoverTimeline.pressed)
            phase = "Arm B holding in U-clip";
        else if (t >= kHandoverTimeline.routed)
            phase = "Arm B pressing into U-clip";
        else if (t >= kHandoverTimeline.releaseA)
            phase = "Arm B threading Pegs 3 & 4";
        else if (t >= kHandoverTimeline.graspB)
            phase = "Hand-over: dual hold (A + B)";
        else if (t >= kHandoverTimeline.handoverStart)
            phase = "Hand-over: Arm B approaching tip";
        ImGui::Text("phase           %s", phase);
        ImGui::Text("in clip         %.0f %%", 100.0 * sim->clipSeatedFraction(0));
    }

    if (activeScene == SceneId::FrankaRouting)
    {
        const double t = sim->time();
        const char* phase = "Panda approaching cable tip";
        if (t >= kFrankaTimeline.released)
            phase = "Released — Panda retracting";
        else if (t >= kFrankaTimeline.pressed)
            phase = "Panda holding in U-clip";
        else if (t >= kFrankaTimeline.routed)
            phase = "Panda pressing into U-clip";
        else if (t >= kFrankaTimeline.grasp)
            phase = "Panda threading Pegs 1-4";
        else if (t >= kFrankaTimeline.descend)
            phase = "Panda closing fingers on tip";
        ImGui::Text("phase           %s", phase);
        ImGui::Text("in clip         %.0f %%", 100.0 * sim->clipSeatedFraction(0));
    }

    if (sim->time() == 0.0)
        ImGui::Text("Newton          not started");
    else
        ImGui::Text("Newton          %d iter, %s", report.iterations, report.converged ? "converged" : "NOT converged");
    ImGui::Text("leftover force  %.2e N", report.gradientNorm);
    ImGui::Text("max strain      %.2e", sim->rod().edgeStrains().cwiseAbs().maxCoeff());

    const double r = sim->rod().material().radius;
    if (!sim->contactScene().pegs.empty())
        ImGui::Text("peg pen         %.2f %% of r", 100.0 * sim->maxPegPenetration() / r);
    if (sim->contactScene().selfContact)
        ImGui::Text("self pen        %.2f %% of r", 100.0 * sim->maxSelfPenetration() / r);
    if (!sim->contactScene().rings.empty())
    {
        ImGui::Text("ring pen        %.2f %% of r", 100.0 * sim->maxRingPenetration() / r);
        if (const auto arc = sim->threadedArcLength(0))
        {
            double length = 0.0;
            for (int e = 0; e < sim->rod().numEdges(); ++e)
                length += sim->rod().restEdgeLength(e);
            ImGui::Text("ring            %.1f mm left | %.1f mm right", 1e3 * *arc, 1e3 * (length - *arc));
        }
        else
        {
            ImGui::Text("ring            cable ran out");
        }
    }
    if (sim->contactScene().hasFriction())
        ImGui::Text("fric contacts   %d", sim->activeFrictionContacts());
    if (sim->plasticity.enabled)
        ImGui::Text("max kappa_bar   %.1f 1/m", sim->rod().restCurvatureMagnitudes().maxCoeff());

    ImGui::SeparatorText("Energy [J]");
    ImGui::Text("kinetic         %+.3e", kinetic);
    ImGui::Text("gravity         %+.3e", gravity);
    ImGui::Text("stretch         %+.3e", stretch);
    ImGui::Text("bend            %+.3e", bend);
    ImGui::Text("twist           %+.3e", twist);
    if (!sim->contactScene().empty())
        ImGui::Text("contact         %+.3e", contact);
    if (sim->contactScene().hasFriction())
        ImGui::Text("friction work   %+.3e", friction);
    ImGui::Text("total           %+.3e", kinetic + gravity + stretch + bend + twist + contact);
}

void callback()
{
    const ImGuiIO& io = ImGui::GetIO();
    // Keep our panel on the right and start both panels folded on launch.
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 10.0f, 10.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowCollapsed(true, ImGuiCond_Once);
    ImGui::SetWindowCollapsed("Structures", true, ImGuiCond_Once);
    ImGui::Begin("Simulation", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::PushItemWidth(ImGui::GetFontSize() * 8.0f);

    const SceneId previousScene = activeScene;
    int selected = static_cast<int>(activeScene);
    if (ImGui::Combo("scene", &selected, kSceneNames, IM_ARRAYSIZE(kSceneNames)))
    {
        activeScene = static_cast<SceneId>(selected);
        playing = false;
        if (activeScene != previousScene)
        {
            if (activeScene == SceneId::RingClip)
                settings.material = ringClipSettings().material;
            else if (activeScene == SceneId::GripperHandover || activeScene == SceneId::FrankaRouting)
            {
                settings = harnessSettings();
                settings.plasticityPreset = PlasticityPreset::SemiPlastic;
            }
            else if (previousScene == SceneId::RingClip || previousScene == SceneId::GripperHandover ||
                     previousScene == SceneId::FrankaRouting)
                settings.material = SceneSettings{}.material;
        }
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
    ImGui::Checkbox("record PNGs (output/capture/)", &recordingFrames);
    if (recordingFrames)
        ImGui::Text("captured        %d frames", recordedFrameCount);

    const double hMin = 1e-4, hMax = 1.0;
    if (ImGui::SliderScalar("h [s]", ImGuiDataType_Double, &timeStep, &hMin, &hMax, "%.4f",
                            ImGuiSliderFlags_Logarithmic))
    {
        if (activeScene == SceneId::HarnessBoard)
            harness.setTimeStep(timeStep);
        else
            sim->timeStep = timeStep;
    }

    ImGui::SeparatorText("Applied on Reset");
    if (activeScene == SceneId::HarnessBoard)
    {
        harness.settingsPanel();
        if (playing || stepOnce)
        {
            harness.step();
            saveCapturedFrame();
        }
        if (harness.finished())
            playing = false;
        harness.statePanel();
    }
    else
    {
        drawSceneControls();
        if (playing || stepOnce)
        {
            sim->step();
            updateCable();
            saveCapturedFrame();
            if ((activeScene == SceneId::GripperHandover && sim->time() >= kHandoverTimeline.end) ||
                (activeScene == SceneId::FrankaRouting && sim->time() >= kFrankaTimeline.end))
                playing = false;
        }
        drawSceneState();
    }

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
