// Headless simulation exporter for offline Blender rendering (blender/render_cable.py).
//
// Usage:
//   ./build/export_scene <scene> <output.json>
//
// Scenes:
//   harness       - 4-peg + U-clip harness board, 3 materials side-by-side (11.0 s)
//   handover      - Two-gripper hand-over on the harness board (9.8 s)
//   knot          - Overhand knot with self-contact (5.8 s)
//   knot_no_self  - Overhand knot without self-contact (5.8 s)
//   twist_loop    - Self-contacting twist-buckling loop, 6 turns, 100 nodes (4.0 s)
//   ring_hold     - Ring clip with mu = 0.50 (holds after release, 4.5 s)
//   ring_slip     - Ring clip with mu = 0.10 (runs out after release, 4.5 s)
//   franka        - 7-DOF Franka Emika Panda picking up and routing the cable (9.6 s)

#include "Contact.h"
#include "FrankaIK.h"
#include "Scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace
{

struct FingerPose
{
    Vec3 center = Vec3::Zero();
    Mat3 axes = Mat3::Identity();
};

struct GripperFrame
{
    bool visible = false;
    std::array<FingerPose, 2> fingers;
};

struct CableFrame
{
    MatX3 positions;
    MatX3 directors;
    VecX restCurvature;
};

struct FrankaFrame
{
    bool enabled = false;
    std::array<franka::Mat4, 10> transforms;
    double fingerOpen = 0.0;
};

struct FrameData
{
    double time = 0.0;
    double retractSink = 0.0;
    std::vector<CableFrame> cables;
    std::vector<GripperFrame> grippers;
    std::vector<FrankaFrame> frankas;
};

struct BoardDef
{
    std::string name;
    Vec3 center;
    Vec3 half;
    std::array<double, 3> color;
};

struct PegDef
{
    std::string name;
    Peg peg;
    double retractHeight = 0.0;
    bool retracts = false;
};

struct UClipDef
{
    std::string name;
    UClip uclip;
    bool isGuide = false;
};

struct RingDef
{
    std::string name;
    RingClip ring;
};

struct CableDef
{
    std::string name;
    double radius = 0.001;
    std::array<double, 3> color = {0.85, 0.45, 0.15};
    std::array<double, 3> stripeColor = {0.96, 0.96, 0.98};
    bool showStripe = false;
    int routedFrame = -1;
    int numNodes = 0;
};

struct GripperDef
{
    std::string name;
    std::array<double, 3> color = {0.15, 0.15, 0.17};
    Vec3 half = Vec3(0.005, 0.0015, 0.010);
};

struct ExportData
{
    std::string scene;
    int fps = 60;
    Vec3 camEye = Vec3::Zero();
    Vec3 camTarget = Vec3::Zero();
    double camLens = 45.0;
    std::vector<BoardDef> boards;
    std::vector<PegDef> pegs;
    std::vector<UClipDef> uclips;
    std::vector<RingDef> rings;
    std::vector<CableDef> cables;
    std::vector<GripperDef> grippers;
    int numFrankas = 0;
    double frankaCableRadius = 0.0025;
    std::vector<FrameData> frames;
};

// Compute animated two-finger jaw pose with smooth approach before graspTime and lift after releaseTime.
GripperFrame computeGripperFrame(const Gripper& gripper, double time, double cableRadius, const Vec3& half)
{
    double openBefore = 0.0, liftBefore = 0.0;
    if (std::isfinite(gripper.graspTime()))
    {
        const double untilGrasp = std::max(0.0, gripper.graspTime() - time);
        openBefore = 0.008 * std::min(1.0, untilGrasp / 0.15);
        liftBefore = 0.15 * std::max(0.0, untilGrasp - 0.15);
    }

    double openAfter = 0.0, liftAfter = 0.0;
    if (std::isfinite(gripper.releaseTime()))
    {
        const double sinceRelease = std::max(0.0, time - gripper.releaseTime());
        openAfter = 0.008 * std::min(1.0, sinceRelease / 0.15);
        liftAfter = 0.15 * std::max(0.0, sinceRelease - 0.15);
    }

    const double open = std::max(openBefore, openAfter);
    const double lift = std::max(liftBefore, liftAfter);

    GripperFrame out;
    out.visible = (lift < 0.06);
    if (!out.visible)
        return out;

    const GripperWaypoint at = gripper.evaluate(time);
    Vec3 tx(at.tangent.x(), at.tangent.y(), 0.0);
    if (tx.squaredNorm() < 1e-12)
        tx = Vec3::UnitX();
    else
        tx.normalize();

    Mat3 axes;
    axes.row(0) = tx.transpose();
    axes.row(2) = Vec3::UnitZ().transpose();
    axes.row(1) = axes.row(2).cross(axes.row(0));

    for (int side = 0; side < 2; ++side)
    {
        const Vec3 sideways = (side == 0 ? 1.0 : -1.0) * (cableRadius + half.y() + open) * axes.row(1).transpose();
        const Vec3 up(0.0, 0.0, half.z() - 0.8 * cableRadius + lift);
        out.fingers[side].center = at.position + sideways + up;
        out.fingers[side].axes = axes;
    }
    return out;
}

void writeVec3(std::ostream& os, const Vec3& v)
{
    os << "[" << v.x() << "," << v.y() << "," << v.z() << "]";
}

void writeMat3(std::ostream& os, const Mat3& m)
{
    os << "[[";
    os << m(0, 0) << "," << m(0, 1) << "," << m(0, 2) << "],[";
    os << m(1, 0) << "," << m(1, 1) << "," << m(1, 2) << "],[";
    os << m(2, 0) << "," << m(2, 1) << "," << m(2, 2) << "]]";
}

void writeJson(const ExportData& data, const std::string& path)
{
    std::filesystem::path outPath(path);
    if (outPath.has_parent_path())
        std::filesystem::create_directories(outPath.parent_path());

    std::ofstream os(path);
    if (!os)
        throw std::runtime_error("Could not open output file: " + path);
    os << std::setprecision(6);

    os << "{\n";
    os << "  \"scene\": \"" << data.scene << "\",\n";
    os << "  \"fps\": " << data.fps << ",\n";
    os << "  \"num_frames\": " << data.frames.size() << ",\n";
    os << "  \"camera\": {\"eye\": ";
    writeVec3(os, data.camEye);
    os << ", \"target\": ";
    writeVec3(os, data.camTarget);
    os << ", \"lens\": " << data.camLens << "},\n";

    os << "  \"boards\": [\n";
    for (size_t i = 0; i < data.boards.size(); ++i)
    {
        const auto& b = data.boards[i];
        os << "    {\"name\": \"" << b.name << "\", \"center\": ";
        writeVec3(os, b.center);
        os << ", \"half\": ";
        writeVec3(os, b.half);
        os << ", \"color\": [" << b.color[0] << "," << b.color[1] << "," << b.color[2] << "]}";
        os << (i + 1 < data.boards.size() ? ",\n" : "\n");
    }
    os << "  ],\n";

    os << "  \"pegs\": [\n";
    for (size_t i = 0; i < data.pegs.size(); ++i)
    {
        const auto& p = data.pegs[i];
        os << "    {\"name\": \"" << p.name << "\", \"center\": ";
        writeVec3(os, p.peg.center);
        os << ", \"axis\": ";
        writeVec3(os, p.peg.axis);
        os << ", \"radius\": " << p.peg.radius << ", \"half_height\": " << p.peg.halfHeight
           << ", \"retract_height\": " << p.retractHeight
           << ", \"retracts\": " << (p.retracts ? "true" : "false") << "}";
        os << (i + 1 < data.pegs.size() ? ",\n" : "\n");
    }
    os << "  ],\n";

    os << "  \"uclips\": [\n";
    for (size_t i = 0; i < data.uclips.size(); ++i)
    {
        const auto& uc = data.uclips[i];
        const contact::ClipGeometry geom(uc.uclip);
        double maxTop = 0.0;
        os << "    {\"name\": \"" << uc.name << "\", \"is_guide\": " << (uc.isGuide ? "true" : "false")
           << ", \"retracts\": " << (geom.retracts ? "true" : "false") << ", \"plates\": [";
        for (size_t k = 0; k < geom.plates.size(); ++k)
        {
            const Vec3 center = geom.center + geom.axes.transpose() * geom.plates[k].center;
            const Vec3 half = geom.plates[k].half + Vec3::Constant(geom.wallRadius);
            maxTop = std::max(maxTop, center.z() + half.z());
            os << "{\"center\": ";
            writeVec3(os, center);
            os << ", \"half\": ";
            writeVec3(os, half);
            os << ", \"axes\": ";
            writeMat3(os, geom.axes);
            os << "}" << (k + 1 < geom.plates.size() ? "," : "");
        }
        os << "], \"retract_height\": " << maxTop << "}";
        os << (i + 1 < data.uclips.size() ? ",\n" : "\n");
    }
    os << "  ],\n";

    os << "  \"rings\": [\n";
    for (size_t i = 0; i < data.rings.size(); ++i)
    {
        const auto& rg = data.rings[i];
        os << "    {\"name\": \"" << rg.name << "\", \"center\": ";
        writeVec3(os, rg.ring.center);
        os << ", \"axis\": ";
        writeVec3(os, rg.ring.axis);
        os << ", \"ring_radius\": " << rg.ring.ringRadius << ", \"wire_radius\": " << rg.ring.wireRadius << "}";
        os << (i + 1 < data.rings.size() ? ",\n" : "\n");
    }
    os << "  ],\n";

    os << "  \"cables\": [\n";
    for (size_t i = 0; i < data.cables.size(); ++i)
    {
        const auto& c = data.cables[i];
        os << "    {\"name\": \"" << c.name << "\", \"radius\": " << c.radius << ", \"color\": [" << c.color[0] << ","
           << c.color[1] << "," << c.color[2] << "], \"stripe_color\": [" << c.stripeColor[0] << ","
           << c.stripeColor[1] << "," << c.stripeColor[2] << "], \"show_stripe\": " << (c.showStripe ? "true" : "false")
           << ", \"routed_frame\": " << c.routedFrame << ", \"num_nodes\": " << c.numNodes << "}";
        os << (i + 1 < data.cables.size() ? ",\n" : "\n");
    }
    os << "  ],\n";

    os << "  \"grippers\": [\n";
    for (size_t i = 0; i < data.grippers.size(); ++i)
    {
        const auto& g = data.grippers[i];
        os << "    {\"name\": \"" << g.name << "\", \"color\": [" << g.color[0] << "," << g.color[1] << ","
           << g.color[2] << "], \"half\": ";
        writeVec3(os, g.half);
        os << "}";
        os << (i + 1 < data.grippers.size() ? ",\n" : "\n");
    }
    os << "  ],\n";
    os << "  \"num_frankas\": " << data.numFrankas << ",\n";
    os << "  \"franka_cable_radius\": " << data.frankaCableRadius << ",\n";

    os << "  \"frames\": [\n";
    for (size_t f = 0; f < data.frames.size(); ++f)
    {
        const auto& fr = data.frames[f];
        os << "    {\"time\": " << fr.time << ", \"retract_sink\": " << fr.retractSink << ", \"cables\": [";
        for (size_t ci = 0; ci < fr.cables.size(); ++ci)
        {
            const auto& cf = fr.cables[ci];
            os << "{\"positions\": [";
            for (int i = 0; i < cf.positions.rows(); ++i)
            {
                writeVec3(os, cf.positions.row(i).transpose());
                if (i + 1 < cf.positions.rows())
                    os << ",";
            }
            os << "], \"directors\": [";
            for (int i = 0; i < cf.directors.rows(); ++i)
            {
                writeVec3(os, cf.directors.row(i).transpose());
                if (i + 1 < cf.directors.rows())
                    os << ",";
            }
            os << "]}";
            if (ci + 1 < fr.cables.size())
                os << ",";
        }
        os << "], \"grippers\": [";
        for (size_t gi = 0; gi < fr.grippers.size(); ++gi)
        {
            const auto& gf = fr.grippers[gi];
            os << "{\"visible\": " << (gf.visible ? "true" : "false") << ", \"fingers\": [";
            for (int side = 0; side < 2; ++side)
            {
                os << "{\"center\": ";
                writeVec3(os, gf.fingers[side].center);
                os << ", \"axes\": ";
                writeMat3(os, gf.fingers[side].axes);
                os << "}" << (side == 0 ? "," : "");
            }
            os << "]}";
            if (gi + 1 < fr.grippers.size())
                os << ",";
        }
        os << "]";
        if (!fr.frankas.empty())
        {
            os << ", \"frankas\": [";
            for (size_t a = 0; a < fr.frankas.size(); ++a)
            {
                const auto& arm = fr.frankas[a];
                os << "{\"finger_open\": " << arm.fingerOpen << ", \"transforms\": [";
                for (int k = 0; k < 10; ++k)
                {
                    const Vec3 p = arm.transforms[k].block<3, 1>(0, 3);
                    const Mat3 R = arm.transforms[k].block<3, 3>(0, 0);
                    os << "{\"pos\": ";
                    writeVec3(os, p);
                    os << ", \"rot\": ";
                    writeMat3(os, R);
                    os << "}" << (k < 9 ? "," : "");
                }
                os << "]}" << (a + 1 < fr.frankas.size() ? "," : "");
            }
            os << "]";
        }
        os << "}" << (f + 1 < data.frames.size() ? ",\n" : "\n");
    }
    os << "  ]\n";
    os << "}\n";
}

ExportData runHarness()
{
    ExportData out;
    out.scene = "harness";
    out.fps = 60;
    constexpr double kSpacing = 0.22;
    const Vec3 center(0.28, -kSpacing, 0.0);
    out.camTarget = center;
    out.camEye = center + Vec3(0.02, -0.68, 0.98);
    out.camLens = 44.0;

    constexpr std::array<PlasticityPreset, 3> presets = {PlasticityPreset::Elastic, PlasticityPreset::SemiPlastic,
                                                         PlasticityPreset::Plastic};
    constexpr std::array<std::array<double, 3>, 3> colors = {
        {{0.04, 0.28, 0.78}, {0.88, 0.30, 0.03}, {0.03, 0.50, 0.24}}};

    const SceneSettings base = harnessSettings();
    const double dt = 1.0 / out.fps;
    const int totalSteps = static_cast<int>(std::lround(kHarnessTimeline.end / dt));
    const int routedFrame = static_cast<int>(std::lround(kHarnessTimeline.released / dt)) - 1;
    const Vec3 jawHalf(0.005, 0.0015, 0.010);

    std::array<std::unique_ptr<Simulator>, 3> sims;
    for (int k = 0; k < 3; ++k)
    {
        SceneSettings s = base;
        s.plasticityPreset = presets[k];
        const Vec3 offset(0.0, -kSpacing * k, 0.0);
        sims[k] = makeHarnessBoard(s, offset);
        sims[k]->timeStep = dt;

        const std::string tag = plasticityPresetName(presets[k]);
        out.boards.push_back({"board_" + tag, offset + Vec3(0.24, -0.01, -0.017), Vec3(0.56, 0.10, 0.017),
                              {0.88, 0.89, 0.91}});

        const ContactScene& cs = sims[k]->contactScene();
        for (size_t p = 0; p < cs.pegs.size(); ++p)
            out.pegs.push_back({"peg_" + tag + "_" + std::to_string(p), cs.pegs[p],
                                cs.pegs[p].center.z() + cs.pegs[p].halfHeight, true});
        for (size_t c = 0; c < cs.clips.size(); ++c)
            out.uclips.push_back({"clip_" + tag + "_" + std::to_string(c), cs.clips[c], !cs.clips[c].retracts});

        out.cables.push_back({tag, s.material.radius, colors[k], {0.96, 0.96, 0.98}, false, routedFrame,
                              sims[k]->rod().numNodes()});
        out.grippers.push_back({"tip_" + tag, {0.14, 0.15, 0.18}, jawHalf});
        out.grippers.push_back({"tail_" + tag, {0.14, 0.15, 0.18}, jawHalf});
    }

    // Run the 3 boards in parallel and store per-frame snapshots.
    std::array<std::vector<CableFrame>, 3> cableFrames;
    std::array<std::vector<std::array<GripperFrame, 2>>, 3> gripFrames;
    for (int k = 0; k < 3; ++k)
    {
        cableFrames[k].resize(totalSteps + 1);
        gripFrames[k].resize(totalSteps + 1);
    }

    std::array<std::thread, 3> threads;
    for (int k = 0; k < 3; ++k)
    {
        threads[k] = std::thread(
            [&, k]
            {
                Simulator& sim = *sims[k];
                const double r = sim.rod().material().radius;
                for (int s = 0; s <= totalSteps; ++s)
                {
                    if (s > 0)
                        sim.step();
                    cableFrames[k][s] = {sim.rod().positions(), sim.rod().materialDirectors(),
                                         sim.rod().restCurvatureMagnitudes()};
                    gripFrames[k][s][0] = computeGripperFrame(sim.grippers()[0], sim.time(), r, jawHalf);
                    gripFrames[k][s][1] = computeGripperFrame(sim.grippers()[1], sim.time(), r, jawHalf);
                }
            });
    }
    for (auto& t : threads)
        t.join();

    const double sinkTime = kHarnessTimeline.retracted - kHarnessTimeline.retracting;
    out.frames.resize(totalSteps + 1);
    for (int s = 0; s <= totalSteps; ++s)
    {
        const double t = s * dt;
        FrameData& fr = out.frames[s];
        fr.time = t;
        fr.retractSink = std::clamp((t - kHarnessTimeline.retracting) / sinkTime, 0.0, 1.0);
        for (int k = 0; k < 3; ++k)
        {
            fr.cables.push_back(std::move(cableFrames[k][s]));
            fr.grippers.push_back(gripFrames[k][s][0]);
            fr.grippers.push_back(gripFrames[k][s][1]);
        }
    }
    return out;
}

ExportData runHandover()
{
    ExportData out;
    out.scene = "handover";
    out.fps = 60;
    out.numFrankas = 2;

    // Elevated ~52-deg view looking cleanly down over all 4 pegs, the U-clip, and the feed guide,
    // with both official Franka Emika Panda arms framed cleanly behind the harness board.
    out.camTarget = Vec3(0.25, 0.07, 0.12);
    out.camEye = Vec3(0.25, -0.82, 1.08);
    out.camLens = 34.0;

    SceneSettings s = harnessSettings();
    s.plasticityPreset = PlasticityPreset::SemiPlastic;
    out.frankaCableRadius = s.material.radius;

    const double dt = 1.0 / out.fps;
    const int totalSteps = static_cast<int>(std::lround(kHandoverTimeline.end / dt));
    const Vec3 jawHalf(0.005, 0.0015, 0.010);

    auto sim = makeGripperHandover(s);
    sim->timeStep = dt;

    out.boards.push_back({"board", Vec3(0.24, -0.01, -0.017), Vec3(0.56, 0.10, 0.017), {0.88, 0.89, 0.91}});
    const ContactScene& cs = sim->contactScene();
    for (size_t p = 0; p < cs.pegs.size(); ++p)
        out.pegs.push_back({"peg_" + std::to_string(p), cs.pegs[p], 0.0, false});
    for (size_t c = 0; c < cs.clips.size(); ++c)
        out.uclips.push_back({"clip_" + std::to_string(c), cs.clips[c], !cs.clips[c].retracts});

    out.cables.push_back({"Cable", s.material.radius, {0.88, 0.30, 0.03}, {0.96, 0.96, 0.98}, false, -1,
                          sim->rod().numNodes()});
    // Tail feeder stays a compact fixture jaw on the left; Arms A and B are full Franka Panda robots.
    out.grippers.push_back({"tail", {0.10, 0.11, 0.14}, jawHalf});

    const auto bases = handoverFrankaBases();
    const auto initTargets = handoverFrankaTargetsAt(*sim, 0.0);
    std::array<franka::Vec7, 2> qArms = {
        franka::solveIK(initTargets[0].tcp, franka::homeJoints(), bases[0], franka::homeJoints(), 200),
        franka::solveIK(initTargets[1].tcp, franka::homeJoints(), bases[1], franka::homeJoints(), 200),
    };

    out.frames.resize(totalSteps + 1);
    const double r = s.material.radius;
    for (int step = 0; step <= totalSteps; ++step)
    {
        if (step > 0)
            sim->step();

        const auto targets = handoverFrankaTargetsAt(*sim, sim->time());
        FrameData& fr = out.frames[step];
        fr.time = sim->time();
        fr.cables.push_back({sim->rod().positions(), sim->rod().materialDirectors(), sim->rod().restCurvatureMagnitudes()});
        fr.grippers.push_back(computeGripperFrame(sim->grippers()[2], sim->time(), r, jawHalf));
        fr.frankas.resize(2);
        for (int a = 0; a < 2; ++a)
        {
            qArms[a] = franka::solveIK(targets[a].tcp, qArms[a], bases[a]);
            fr.frankas[a].enabled = true;
            fr.frankas[a].transforms = franka::forwardKinematics(qArms[a], bases[a]);
            fr.frankas[a].fingerOpen = targets[a].fingerOpen;
        }
    }
    return out;
}

ExportData runKnot(bool withSelfContact)
{
    ExportData out;
    out.scene = withSelfContact ? "knot" : "knot_no_self";
    out.fps = 60;
    out.camTarget = Vec3(-0.02, 0.0, 0.005);
    out.camEye = Vec3(-0.02, -0.17, 0.055);
    out.camLens = 50.0;

    SceneSettings s;
    s.selfContact = withSelfContact;
    auto sim = makeOverhandKnot(s);
    const double dt = 1.0 / out.fps;
    sim->timeStep = dt;
    const int totalSteps = static_cast<int>(std::lround(5.8 / dt));

    out.cables.push_back({"Knot", s.material.radius, {0.82, 0.22, 0.03}, {0.95, 0.95, 0.97}, true, -1,
                          sim->rod().numNodes()});

    out.frames.resize(totalSteps + 1);
    for (int step = 0; step <= totalSteps; ++step)
    {
        if (step > 0)
            sim->step();
        FrameData& fr = out.frames[step];
        fr.time = sim->time();
        fr.cables.push_back({sim->rod().positions(), sim->rod().materialDirectors(), sim->rod().restCurvatureMagnitudes()});
    }
    return out;
}

ExportData runTwistLoop()
{
    ExportData out;
    out.scene = "twist_loop";
    out.fps = 60;

    SceneSettings s;
    s.numNodes = 100;
    s.twistTurns = 6.0;
    s.slackFraction = 0.35;
    s.selfContact = true;
    s.selfFriction = 0.10;
    auto sim = makeTwistBuckling(s);
    const double dt = 1.0 / out.fps;
    sim->timeStep = dt;
    const int totalSteps = static_cast<int>(std::lround(4.0 / dt));

    out.camTarget = Vec3(0.16, 0.0, 0.01);
    out.camEye = Vec3(0.16, -0.44, 0.16);
    out.camLens = 50.0;

    // Bright contrasting white stripe along m1 so torsion & twist-to-writhe conversion pop visually!
    out.cables.push_back({"TwistLoop", s.material.radius, {0.04, 0.28, 0.78}, {0.95, 0.93, 0.85}, true, -1,
                          sim->rod().numNodes()});

    out.frames.resize(totalSteps + 1);
    for (int step = 0; step <= totalSteps; ++step)
    {
        if (step > 0)
            sim->step();
        FrameData& fr = out.frames[step];
        fr.time = sim->time();
        fr.cables.push_back({sim->rod().positions(), sim->rod().materialDirectors(), sim->rod().restCurvatureMagnitudes()});
    }
    return out;
}

ExportData runRing(double mu, const std::string& name)
{
    ExportData out;
    out.scene = name;
    out.fps = 60;
    out.camTarget = Vec3(0.0, 0.0, -0.065);
    out.camEye = Vec3(0.11, -0.26, 0.035);
    out.camLens = 35.0;

    SceneSettings s = ringClipSettings();
    s.ringFriction = mu;
    auto sim = makeRingClip(s);
    const double dt = 1.0 / out.fps;
    sim->timeStep = dt;
    const int totalSteps = static_cast<int>(std::lround(4.5 / dt));

    for (size_t k = 0; k < sim->contactScene().rings.size(); ++k)
        out.rings.push_back({"ring_" + std::to_string(k), sim->contactScene().rings[k]});

    const std::array<double, 3> col = (mu >= 0.3) ? std::array<double, 3>{0.03, 0.46, 0.24}
                                                  : std::array<double, 3>{0.78, 0.12, 0.06};
    out.cables.push_back({"RingCable", s.material.radius, col, {0.97, 0.97, 0.98}, false, -1, sim->rod().numNodes()});

    out.frames.resize(totalSteps + 1);
    for (int step = 0; step <= totalSteps; ++step)
    {
        if (step > 0)
            sim->step();
        FrameData& fr = out.frames[step];
        fr.time = sim->time();
        fr.cables.push_back({sim->rod().positions(), sim->rod().materialDirectors(), sim->rod().restCurvatureMagnitudes()});
    }
    return out;
}

ExportData runFranka()
{
    ExportData out;
    out.scene = "franka";
    out.fps = 60;
    out.numFrankas = 1;

    // Wide 3/4 studio shot showing the entire Franka Emika Panda arm (including high elbow)
    // rising behind the board and the full 4-peg harness board + U-clip in the foreground.
    out.camTarget = Vec3(0.24, 0.14, 0.27);
    out.camEye = Vec3(0.14, -1.12, 0.72);
    out.camLens = 36.0;

    SceneSettings s = harnessSettings();
    s.plasticityPreset = PlasticityPreset::SemiPlastic;
    out.frankaCableRadius = s.material.radius;

    const double dt = 1.0 / out.fps;
    const int totalSteps = static_cast<int>(std::lround(kFrankaTimeline.end / dt));
    const Vec3 jawHalf(0.005, 0.0015, 0.010);

    auto sim = makeFrankaRouting(s);
    sim->timeStep = dt;

    out.boards.push_back({"board", Vec3(0.24, -0.01, -0.017), Vec3(0.56, 0.10, 0.017), {0.88, 0.89, 0.91}});
    const ContactScene& cs = sim->contactScene();
    for (size_t p = 0; p < cs.pegs.size(); ++p)
        out.pegs.push_back({"peg_" + std::to_string(p), cs.pegs[p], 0.0, false});
    for (size_t c = 0; c < cs.clips.size(); ++c)
        out.uclips.push_back({"clip_" + std::to_string(c), cs.clips[c], !cs.clips[c].retracts});

    out.cables.push_back({"Cable", s.material.radius, {0.88, 0.30, 0.03}, {0.96, 0.96, 0.98}, false, -1,
                          sim->rod().numNodes()});
    // Only render the tail feeder gripper as a standalone fixture jaw; the tip is held by the Franka Panda Hand!
    out.grippers.push_back({"tail", {0.10, 0.11, 0.14}, jawHalf});

    const franka::Pose basePose = franka::defaultHarnessBasePose();
    franka::Vec7 qArm = franka::solveIK(frankaTargetAt(*sim, 0.0).tcp, franka::homeJoints(), basePose,
                                        franka::homeJoints(), 200);

    out.frames.resize(totalSteps + 1);
    const double r = s.material.radius;
    for (int step = 0; step <= totalSteps; ++step)
    {
        if (step > 0)
            sim->step();

        const FrankaTarget target = frankaTargetAt(*sim, sim->time());
        qArm = franka::solveIK(target.tcp, qArm, basePose);

        FrameData& fr = out.frames[step];
        fr.time = sim->time();
        fr.cables.push_back({sim->rod().positions(), sim->rod().materialDirectors(), sim->rod().restCurvatureMagnitudes()});
        fr.grippers.push_back(computeGripperFrame(sim->grippers()[1], sim->time(), r, jawHalf));
        FrankaFrame arm;
        arm.enabled = true;
        arm.transforms = franka::forwardKinematics(qArm, basePose);
        arm.fingerOpen = target.fingerOpen;
        fr.frankas.push_back(arm);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: export_scene <harness|handover|franka|knot|knot_no_self|twist_loop|ring_hold|ring_slip> <out.json>\n";
        return 1;
    }

    const std::string scene = argv[1];
    const std::string outPath = argv[2];

    ExportData data;
    if (scene == "harness")
        data = runHarness();
    else if (scene == "handover")
        data = runHandover();
    else if (scene == "franka")
        data = runFranka();
    else if (scene == "knot")
        data = runKnot(true);
    else if (scene == "knot_no_self")
        data = runKnot(false);
    else if (scene == "twist_loop")
        data = runTwistLoop();
    else if (scene == "ring_hold")
        data = runRing(0.50, "ring_hold");
    else if (scene == "ring_slip")
        data = runRing(0.10, "ring_slip");
    else
    {
        std::cerr << "Unknown scene: " << scene << "\n";
        return 1;
    }

    writeJson(data, outPath);
    std::cout << "[export_scene] Wrote " << data.frames.size() << " frames of '" << scene << "' -> " << outPath << "\n";
    return 0;
}
