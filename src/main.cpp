// Viewer: runs a scene and draws it with Polyscope.
// Polyscope calls `callback` once per frame; when playing, each frame does one
// simulation step, so with h = 1/60 s the simulation runs in real time.

#include "Frames.h"
#include "HarnessView.h"
#include "Scenes.h"

#include <polyscope/curve_network.h>
#include <polyscope/point_cloud.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

const char* sceneNames[] = {"Hanging cable", "Cantilever", "Twist buckling", "Single-peg routing",
                            "Harness board", "Overhand knot", "Ring clip", "Gripper hand-over",
                            "Franka arm routing"};
const char* sceneSlugs[] = {"hanging", "cantilever", "twist", "single_peg",
                            "harness", "knot", "ring_clip", "handover", "franka"};
const char* plasticityNames[] = {"Elastic", "Semi-plastic", "Plastic"};
constexpr int kTwistScene = 2;
constexpr int kHarnessScene = 4;
constexpr int kKnotScene = 5;
constexpr int kRingScene = 6;
constexpr int kHandoverScene = 7;
constexpr int kFrankaScene = 8;
int sceneIndex = kHarnessScene;
SceneSettings settings;
std::unique_ptr<Simulator> sim;  // every scene but the harness board, which has its own view
HarnessView harness;
polyscope::CurveNetwork* cable = nullptr;
polyscope::CurveNetworkEdgeScalarQuantity* strainColors = nullptr;
polyscope::CurveNetworkNodeScalarQuantity* twistColors = nullptr;
polyscope::CurveNetworkNodeScalarQuantity* restCurvColors = nullptr;
polyscope::CurveNetworkEdgeVectorQuantity* frameVectors = nullptr;
polyscope::PointCloud* gripperCloud = nullptr;
std::vector<std::array<polyscope::SurfaceMesh*, 2>> jawMeshes;
struct PolyscopeFrankaArm
{
    franka::Pose base;
    franka::Vec7 joints = franka::homeJoints();
    polyscope::CurveNetwork* links = nullptr;
    polyscope::PointCloud* jointCloud = nullptr;
    polyscope::SurfaceMesh* handBody = nullptr;
    std::array<polyscope::SurfaceMesh*, 2> fingers = {nullptr, nullptr};
};
std::vector<PolyscopeFrankaArm> frankaArms;
bool playing = false;
bool recordingFrames = false;
int recordedFrameCount = 0;
double timeStep = 1.0 / 60.0;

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

    // Ring vertices: 0..slices-1 bottom, slices..2*slices-1 top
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

// Build the torus mesh of a ring clip.
void registerRingMesh(const std::string& name, const RingClip& ring, int slices = 48, int sides = 16)
{
    const Vec3 axis = ring.axis.normalized();
    const Vec3 u = frames::initialDirector(axis);
    const Vec3 v = axis.cross(u);

    std::vector<Vec3> verts;
    std::vector<std::array<size_t, 4>> faces;
    for (int i = 0; i < slices; ++i)
    {
        const double a = 2.0 * std::numbers::pi * i / slices;
        const Vec3 radial = std::cos(a) * u + std::sin(a) * v;
        for (int j = 0; j < sides; ++j)
        {
            const double b = 2.0 * std::numbers::pi * j / sides;
            verts.push_back(ring.center + (ring.ringRadius + ring.wireRadius * std::cos(b)) * radial +
                            ring.wireRadius * std::sin(b) * axis);
            const size_t i1 = (i + 1) % slices, j1 = (j + 1) % sides;
            faces.push_back({static_cast<size_t>(i) * sides + j, i1 * sides + j, i1 * sides + j1,
                             static_cast<size_t>(i) * sides + j1});
        }
    }
    auto* mesh = polyscope::registerSurfaceMesh(name, verts, faces);
    mesh->setSurfaceColor({0.22, 0.28, 0.36});
    mesh->setSmoothShade(true);
}

// Cables are drawn three times too thick to be visible from afar, except where the cable touches
// itself or a thin wire: only the true radius shows that surfaces meet without overlapping.
bool drawTrueRadius()
{
    return sceneIndex == kTwistScene || sceneIndex == kKnotScene || sceneIndex == kRingScene ||
           sceneIndex == kHandoverScene || sceneIndex == kFrankaScene;
}

std::vector<Vec3> orientedBoxVerts(const Vec3& center, const Vec3& half, const Mat3& axes)
{
    std::vector<Vec3> v;
    for (double x : {-1.0, 1.0})
        for (double y : {-1.0, 1.0})
            for (double z : {-1.0, 1.0})
                v.push_back(center + axes.transpose() * half.cwiseProduct(Vec3(x, y, z)));
    return v;
}

polyscope::SurfaceMesh* addOrientedBox(const std::string& name, const Vec3& center, const Vec3& half, const Mat3& axes,
                                       const glm::vec3& color)
{
    const std::vector<std::array<size_t, 4>> faces = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                                                      {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    auto* mesh = polyscope::registerSurfaceMesh(name, orientedBoxVerts(center, half, axes), faces);
    mesh->setSurfaceColor(color);
    return mesh;
}

void updateJawMeshes()
{
    if (jawMeshes.size() != sim->grippers().size())
        return;

    const double t = sim->time();
    const double r = sim->rod().material().radius;
    const Vec3 half(0.005, 0.0015, 0.010);

    for (size_t g = 0; g < sim->grippers().size(); ++g)
    {
        if ((sceneIndex == kFrankaScene && g == 0) || (sceneIndex == kHandoverScene && g < 2))
        {
            jawMeshes[g][0]->setEnabled(false);
            jawMeshes[g][1]->setEnabled(false);
            continue;
        }
        const Gripper& gripper = sim->grippers()[g];
        double openBefore = 0.0, liftBefore = 0.0;
        if (std::isfinite(gripper.graspTime()))
        {
            const double untilGrasp = std::max(0.0, gripper.graspTime() - t);
            openBefore = 0.008 * std::min(1.0, untilGrasp / 0.15);
            liftBefore = 0.15 * std::max(0.0, untilGrasp - 0.15);
        }
        double openAfter = 0.0, liftAfter = 0.0;
        if (std::isfinite(gripper.releaseTime()))
        {
            const double sinceRelease = std::max(0.0, t - gripper.releaseTime());
            openAfter = 0.008 * std::min(1.0, sinceRelease / 0.15);
            liftAfter = 0.15 * std::max(0.0, sinceRelease - 0.15);
        }
        const double open = std::max(openBefore, openAfter);
        const double lift = std::max(liftBefore, liftAfter);

        const GripperWaypoint at = gripper.evaluate(t);
        Vec3 tx(at.tangent.x(), at.tangent.y(), 0.0);
        tx = (tx.squaredNorm() > 1e-12) ? tx.normalized() : Vec3::UnitX();
        Mat3 axes;
        axes.row(0) = tx.transpose();
        axes.row(2) = Vec3::UnitZ().transpose();
        axes.row(1) = axes.row(2).cross(axes.row(0));

        for (int side = 0; side < 2; ++side)
        {
            const Vec3 sideways = (side == 0 ? 1.0 : -1.0) * (r + half.y() + open) * axes.row(1).transpose();
            const Vec3 up(0.0, 0.0, half.z() - 0.8 * r + lift);
            jawMeshes[g][side]->updateVertexPositions(orientedBoxVerts(at.position + sideways + up, half, axes));
            jawMeshes[g][side]->setEnabled(lift < 0.06);
        }
    }
}

void updateFrankaMeshes()
{
    if (frankaArms.empty())
        return;

    std::vector<FrankaTarget> targets;
    if (sceneIndex == kFrankaScene)
        targets = {frankaTargetAt(*sim, sim->time())};
    else if (sceneIndex == kHandoverScene)
    {
        const auto pair = handoverFrankaTargetsAt(*sim, sim->time());
        targets = {pair[0], pair[1]};
    }
    if (targets.size() != frankaArms.size())
        return;

    const double r = sim->rod().material().radius;
    const Vec3 fHalf(0.0085, 0.0032, 0.027);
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
            orientedBoxVerts(pFlange + 0.028 * zHand, Vec3(0.019, 0.056, 0.027), axes));
        for (int side = 0; side < 2; ++side)
        {
            const double sign = (side == 0) ? 1.0 : -1.0;
            const Vec3 center = pTcp - 0.023 * zHand + sign * (r + fHalf.y() + targets[a].fingerOpen) * yHand;
            arm.fingers[side]->updateVertexPositions(orientedBoxVerts(center, fHalf, axes));
        }
    }
}

void saveCapturedFrame()
{
    if (!recordingFrames)
        return;
    const std::filesystem::path dir = std::filesystem::path("output") / "capture" / sceneSlugs[sceneIndex];
    std::filesystem::create_directories(dir);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "frame_%06d.png", recordedFrameCount++);
    polyscope::screenshot((dir / buf).string(), false);
}

// Send current node positions, strains, twists, material directors, and gripper markers to Polyscope.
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
            if (g.isActive(sim->time()))
                anyActive = true;
            gripperPos.push_back(sim->rod().position(g.node()));
        }
        gripperCloud->updatePointPositions(gripperPos);
        gripperCloud->setPointColor(anyActive ? glm::vec3(0.15f, 0.55f, 0.85f) : glm::vec3(0.65f, 0.65f, 0.65f));
    }
}

void clearSceneStructures()
{
    polyscope::removeStructure("wall", false);
    polyscope::removeStructure("board", false);
    polyscope::removeStructure("grippers", false);
    polyscope::removeStructure("gripper path", false);
    for (int p = 0; p < 16; ++p)
    {
        polyscope::removeStructure("peg_" + std::to_string(p), false);
        polyscope::removeStructure("ring_" + std::to_string(p), false);
    }
    gripperCloud = nullptr;
}

// Draw scene-specific fixtures: cantilever wall, board, pegs, rings, gripper path.
void drawFixtures()
{
    clearSceneStructures();

    if (sceneIndex == 1)
    {
        const double s = 0.1 * settings.length;
        const double t = 0.02 * settings.length;
        std::vector<Vec3> v;
        for (double x : {-t, 0.0})
            for (double y : {-s, s})
                for (double z : {-s, s})
                    v.push_back(Vec3(x, y, z));
        const std::vector<std::array<size_t, 4>> faces = {
            {0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
        polyscope::registerSurfaceMesh("wall", v, faces)->setSurfaceColor({0.55, 0.55, 0.55});
    }

    const ContactScene& cs = sim->contactScene();
    for (size_t p = 0; p < cs.pegs.size(); ++p)
        registerPegMesh("peg_" + std::to_string(p), cs.pegs[p]);
    for (size_t k = 0; k < cs.rings.size(); ++k)
        registerRingMesh("ring_" + std::to_string(k), cs.rings[k]);

    if (cs.board.enabled)
    {
        if (sceneIndex == kHandoverScene || sceneIndex == kFrankaScene)
        {
            addOrientedBox("board", Vec3(-0.02, -0.01, -0.017), Vec3(0.83, 0.1, 0.017), Mat3::Identity(),
                           {0.90, 0.91, 0.92});
        }
        else
        {
            const double L = settings.length;
            const double z0 = cs.board.z;
            const double t = 0.008;
            std::vector<Vec3> v = {
                Vec3(-0.15 * L, -0.35 * L, z0 - t), Vec3(1.15 * L, -0.35 * L, z0 - t),
                Vec3(1.15 * L, 0.65 * L, z0 - t),   Vec3(-0.15 * L, 0.65 * L, z0 - t),
                Vec3(-0.15 * L, -0.35 * L, z0),     Vec3(1.15 * L, -0.35 * L, z0),
                Vec3(1.15 * L, 0.65 * L, z0),       Vec3(-0.15 * L, 0.65 * L, z0)};
            const std::vector<std::array<size_t, 4>> faces = {
                {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5}};
            polyscope::registerSurfaceMesh("board", v, faces)->setSurfaceColor({0.82, 0.82, 0.80});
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
            addOrientedBox(prefix + std::to_string(c) + "_" + std::to_string(k), center, half, clip.axes, color);
        }
    }

    jawMeshes.clear();
    frankaArms.clear();
    const auto registerPolyscopeFranka = [&](const std::string& tag, const franka::Pose& basePose,
                                             const FrankaTarget& initTarget)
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
        arm.handBody = addOrientedBox(tag + "_hand", Vec3::Zero(), Vec3::Ones(), Mat3::Identity(), {0.92, 0.93, 0.95});
        for (int side = 0; side < 2; ++side)
            arm.fingers[side] = addOrientedBox(tag + "_finger_" + std::to_string(side), Vec3::Zero(), Vec3::Ones(),
                                               Mat3::Identity(), {0.42, 0.46, 0.52});
        frankaArms.push_back(arm);
    };
    const auto makeHiddenPair = [&](const std::string& tag)
    {
        std::array<polyscope::SurfaceMesh*, 2> pair{};
        for (int side = 0; side < 2; ++side)
        {
            pair[side] = addOrientedBox(tag + "_" + std::to_string(side), Vec3::Zero(), Vec3::Constant(1e-4),
                                        Mat3::Identity(), {0.1, 0.1, 0.1});
            pair[side]->setEnabled(false);
        }
        return pair;
    };
    const auto makeTailPair = [&]
    {
        std::array<polyscope::SurfaceMesh*, 2> pair{};
        for (int side = 0; side < 2; ++side)
            pair[side] = addOrientedBox("tail_f" + std::to_string(side), Vec3::Zero(), Vec3::Ones(),
                                        Mat3::Identity(), {0.16, 0.17, 0.20});
        return pair;
    };

    if (sceneIndex == kFrankaScene)
    {
        registerPolyscopeFranka("franka", franka::defaultHarnessBasePose(), frankaTargetAt(*sim, 0.0));
        jawMeshes.push_back(makeHiddenPair("tip_hidden"));
        jawMeshes.push_back(makeTailPair());
    }
    else if (sceneIndex == kHandoverScene)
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
        gripperCloud->setPointRadius((drawTrueRadius() ? 3.0 : 5.5) * settings.material.radius, false);
        gripperCloud->setPointColor({0.15, 0.55, 0.85});

        // Show scripted path for single-peg routing.
        if (sceneIndex == 3 && sim->grippers().front().waypoints().size() >= 2)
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

// (Re)build the scene with the current settings.
void resetScene()
{
    polyscope::removeAllStructures();
    gripperCloud = nullptr;
    jawMeshes.clear();
    recordedFrameCount = 0;
    if (sceneIndex == kHarnessScene)
    {
        harness.build(timeStep);
        return;
    }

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
    case kTwistScene:
        sim = makeTwistBuckling(settings);
        break;
    case kKnotScene:
        sim = makeOverhandKnot(settings);
        break;
    case kRingScene:
        sim = makeRingClip(settings);
        break;
    case kHandoverScene:
        sim = makeGripperHandover(settings);
        break;
    case kFrankaScene:
        sim = makeFrankaRouting(settings);
        break;
    case 3:
    default:
        sim = makeSinglePegRouting(settings);
        break;
    }
    sim->timeStep = timeStep;

    cable = polyscope::registerCurveNetworkLine("cable", sim->rod().positions());
    cable->setRadius((drawTrueRadius() ? 1.0 : 3.0) * settings.material.radius, false);
    cable->setColor({0.85, 0.45, 0.15});

    // Optional quantities under Structures > cable.
    strainColors = cable->addEdgeScalarQuantity("strain", sim->rod().edgeStrains());
    twistColors = cable->addNodeScalarQuantity("twist [rad]", sim->rod().nodeTwists());
    restCurvColors = cable->addNodeScalarQuantity("rest curvature [1/m]", sim->rod().restCurvatureMagnitudes());
    frameVectors = cable->addEdgeVectorQuantity("material frame m1", sim->rod().materialDirectors());
    frameVectors->setVectorLengthScale(0.015, false);
    frameVectors->setEnabled(sceneIndex == kTwistScene);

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

    // Camera framing per scene.
    const float L = static_cast<float>(settings.length);
    if (sceneIndex == kTwistScene)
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
    else if (sceneIndex == kKnotScene)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.18f, -0.04f, -0.04f), glm::vec3(0.18f, 0.04f, 0.07f)};
        polyscope::state::lengthScale = 0.4f;
        const glm::vec3 center(0.0f, 0.0f, 0.015f);
        polyscope::view::lookAt(center + glm::vec3(0.0f, -0.30f, 0.08f), center);
    }
    else if (sceneIndex == kRingScene)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.08f, -0.08f, -0.28f), glm::vec3(0.08f, 0.08f, 0.02f)};
        polyscope::state::lengthScale = 0.4f;
        const glm::vec3 center(0.0f, 0.0f, -0.11f);
        polyscope::view::lookAt(center + glm::vec3(0.12f, -0.34f, 0.08f), center);
    }
    else if (sceneIndex == kHandoverScene)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.35f, -0.25f, -0.05f), glm::vec3(0.85f, 0.65f, 0.75f)};
        polyscope::state::lengthScale = 1.3f;
        const glm::vec3 center(0.25f, 0.08f, 0.14f);
        polyscope::view::lookAt(glm::vec3(0.25f, -0.96f, 0.96f), center);
    }
    else if (sceneIndex == kFrankaScene)
    {
        polyscope::state::boundingBox = {glm::vec3(-0.35f, -0.25f, -0.05f), glm::vec3(0.75f, 0.65f, 0.75f)};
        polyscope::state::lengthScale = 1.2f;
        const glm::vec3 center(0.24f, 0.12f, 0.18f);
        polyscope::view::lookAt(glm::vec3(0.16f, -0.82f, 0.56f), center);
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

    const int previousScene = sceneIndex;
    if (ImGui::Combo("scene", &sceneIndex, sceneNames, IM_ARRAYSIZE(sceneNames)))
    {
        playing = false;
        // Scenes with custom cable properties switch their material automatically.
        if (sceneIndex != previousScene)
        {
            if (sceneIndex == kRingScene)
                settings.material = ringClipSettings().material;
            else if (sceneIndex == kHandoverScene || sceneIndex == kFrankaScene)
            {
                settings = harnessSettings();
                settings.plasticityPreset = PlasticityPreset::SemiPlastic;
            }
            else if (previousScene == kRingScene || previousScene == kHandoverScene || previousScene == kFrankaScene)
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
        if (sceneIndex == kHarnessScene)
            harness.setTimeStep(timeStep);
        else
            sim->timeStep = timeStep;
    }

    ImGui::SeparatorText("Applied on Reset");
    if (sceneIndex == kHarnessScene)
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

        // This panel is wider than the others: keep it on the screen.
        const float overflow = ImGui::GetWindowPos().x + ImGui::GetWindowSize().x - (io.DisplaySize.x - 10.0f);
        if (overflow > 0.0f)
            ImGui::SetWindowPos(ImVec2(ImGui::GetWindowPos().x - overflow, ImGui::GetWindowPos().y));
        ImGui::PopItemWidth();
        ImGui::End();
        return;
    }
    ImGui::InputDouble("E [Pa]", &settings.material.youngsModulus, 0.0, 0.0, "%.2e");
    if (sceneIndex != kKnotScene && sceneIndex != kRingScene && sceneIndex != kHandoverScene &&
        sceneIndex != kFrankaScene)
        ImGui::SliderInt("nodes", &settings.numNodes, 3, 200);
    if (sceneIndex == 1)
        ImGui::Checkbox("clamp (fix node 1 too)", &settings.clamp);
    if (sceneIndex == kTwistScene || sceneIndex == kKnotScene)
    {
        ImGui::Checkbox("self-contact", &settings.selfContact);
        const double muMin = 0.0, muMax = 0.5;
        ImGui::SliderScalar("self mu", ImGuiDataType_Double, &settings.selfFriction, &muMin, &muMax, "%.2f");
    }
    if (sceneIndex == kKnotScene)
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
    if (sceneIndex == kRingScene)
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
    if (sceneIndex == kTwistScene)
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
    if (sceneIndex == kHandoverScene || sceneIndex == kFrankaScene)
    {
        const double muMin = 0.0, muMax = 0.5;
        ImGui::SliderScalar("peg mu", ImGuiDataType_Double, &settings.pegFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("clip mu", ImGuiDataType_Double, &settings.clipFriction, &muMin, &muMax, "%.2f");
        int presetIdx = static_cast<int>(settings.plasticityPreset);
        if (ImGui::Combo("plasticity", &presetIdx, plasticityNames, IM_ARRAYSIZE(plasticityNames)))
            settings.plasticityPreset = static_cast<PlasticityPreset>(presetIdx);
    }
    if (sceneIndex == 3)
    {
        const double wMin = 60.0, wMax = 270.0;
        ImGui::SliderScalar("wrap [deg]", ImGuiDataType_Double, &settings.wrapDegrees, &wMin, &wMax, "%.0f");
        const double muMin = 0.0, muMax = 1.0;
        ImGui::SliderScalar("peg mu", ImGuiDataType_Double, &settings.pegFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("board mu", ImGuiDataType_Double, &settings.boardFriction, &muMin, &muMax, "%.2f");
        int presetIdx = static_cast<int>(settings.plasticityPreset);
        if (ImGui::Combo("plasticity", &presetIdx, plasticityNames, IM_ARRAYSIZE(plasticityNames)))
            settings.plasticityPreset = static_cast<PlasticityPreset>(presetIdx);
        ImGui::Checkbox("release after wrap", &settings.releaseAfterWrap);
    }

    if (playing || stepOnce)
    {
        sim->step();
        updateCable();
        saveCapturedFrame();
        if ((sceneIndex == kHandoverScene && sim->time() >= kHandoverTimeline.end) ||
            (sceneIndex == kFrankaScene && sim->time() >= kFrankaTimeline.end))
            playing = false;
    }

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
    if (sceneIndex == kHandoverScene)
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
    if (sceneIndex == kFrankaScene)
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
    if (!sim->contactScene().pegs.empty())
    {
        const double penRatio = 100.0 * sim->maxPegPenetration() / sim->rod().material().radius;
        ImGui::Text("peg pen         %.2f %% of r", penRatio);
    }
    if (sim->contactScene().selfContact)
        ImGui::Text("self pen        %.2f %% of r", 100.0 * sim->maxSelfPenetration() / sim->rod().material().radius);
    if (!sim->contactScene().rings.empty())
    {
        ImGui::Text("ring pen        %.2f %% of r", 100.0 * sim->maxRingPenetration() / sim->rod().material().radius);
        if (const auto arc = sim->threadedArcLength(0))
        {
            double length = 0.0;
            for (int e = 0; e < sim->rod().numEdges(); ++e)
                length += sim->rod().restEdgeLength(e);
            ImGui::Text("ring            %.1f mm left | %.1f mm right", 1e3 * *arc, 1e3 * (length - *arc));
        }
        else
            ImGui::Text("ring            cable ran out");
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
