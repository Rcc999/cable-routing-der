#pragma once

#include "Scenes.h"
#include "ShapeMetrics.h"

#include <polyscope/curve_network.h>
#include <polyscope/polyscope.h>
#include <polyscope/surface_mesh.h>

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

// Draws the harness-board scene and its part of the panel: the same routing job on up to three
// boards at once, one per material. Unlike the other scenes, the cable is drawn at its true
// thickness, so what looks like touching is touching.
class HarnessView
{
public:
    SceneSettings settings = harnessSettings();
    int shown = 0;  // 0: all three materials, 1 to 3: only that one
    bool colorByPlasticity = false;

    // Register everything with Polyscope (which must be empty) and aim the camera.
    void build(double timeStep)
    {
        settings.material.youngsModulus = std::max(settings.material.youngsModulus, 1e6);
        boards_.clear();
        for (int k = 0; k < 3; ++k)
            if (shown == 0 || shown == k + 1)
                addBoard(static_cast<PlasticityPreset>(k), timeStep);
        draw();

        const float depth = static_cast<float>(kSpacing * (boards_.size() - 1));
        const glm::vec3 center(0.36f, -0.5f * depth, 0.0f);
        polyscope::state::boundingBox = {glm::vec3(-0.75f, -depth - 0.12f, -0.034f), glm::vec3(0.8f, 0.1f, 0.05f)};
        polyscope::state::lengthScale = 1.0f;
        const float distance = boards_.size() > 1 ? 1.0f : 0.75f;
        polyscope::view::lookAt(center + distance * glm::vec3(0.0f, -0.45f, 0.9f), center);
    }

    void setTimeStep(double timeStep)
    {
        for (Board& board : boards_)
            board.sim->timeStep = timeStep;
    }

    bool finished() const { return boards_.front().sim->time() >= kHarnessTimeline.end; }

    // Advance all boards by one step, in parallel.
    void step()
    {
        std::vector<std::thread> threads;
        for (Board& board : boards_)
            threads.emplace_back([&board] { advance(board); });
        for (std::thread& t : threads)
            t.join();
        draw();
    }

    // Widgets for settings that take effect on Reset.
    void settingsPanel()
    {
        ImGui::Combo("material", &shown, "All three\0Elastic\0Semi-plastic\0Plastic\0");
        ImGui::InputDouble("E [Pa]", &settings.material.youngsModulus, 0.0, 0.0, "%.2e");
        const double yMin = 5.0, yMax = 60.0, muMin = 0.0, muMax = 0.5;
        ImGui::SliderScalar("semi yield [1/m]", ImGuiDataType_Double, &settings.semiPlasticYield, &yMin, &yMax, "%.0f");
        ImGui::SliderScalar("peg mu", ImGuiDataType_Double, &settings.pegFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("clip mu", ImGuiDataType_Double, &settings.clipFriction, &muMin, &muMax, "%.2f");
        ImGui::SliderScalar("board mu", ImGuiDataType_Double, &settings.boardFriction, &muMin, &muMax, "%.2f");
        ImGui::Checkbox("retract pegs and clip at the end", &settings.retractFixtures);
        if (ImGui::Checkbox("color by plastic curvature", &colorByPlasticity))
            for (Board& board : boards_)
                if (board.restCurv)
                    board.restCurv->setEnabled(colorByPlasticity);
    }

    void statePanel() const
    {
        const double t = boards_.front().sim->time();
        ImGui::SeparatorText("State");
        ImGui::Text("time   %.2f s", t);
        ImGui::Text("phase  %s", phaseName(t, std::isfinite(boards_.front().sim->contactScene().fixtureRetractTime)));

        if (ImGui::BeginTable("materials", static_cast<int>(boards_.size()) + 1, ImGuiTableFlags_SizingFixedFit))
        {
            // Fixed widths, so that the panel does not grow off the screen as numbers get longer.
            ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("not converged").x);
            for (size_t k = 0; k < boards_.size(); ++k)
                ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Semi-plastic").x);

            const auto row = [&](const char* label, auto&& cell)
            {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(label);
                for (const Board& board : boards_)
                {
                    ImGui::TableNextColumn();
                    cell(board);
                }
            };
            row("", [](const Board& b)
                { ImGui::TextColored(ImVec4(b.color.x, b.color.y, b.color.z, 1.0f), "%s", plasticityPresetName(b.preset)); });
            row("in clip", [](const Board& b) { percentOrDash(b.sim->fixturesActive(), b.sim->clipSeatedFraction(0)); });
            row("bend kept", [](const Board& b)
                {
                    const bool free = b.released() && !b.sim->fixturesActive();
                    percentOrDash(free, free ? shape::keptBend(b.routed, b.sim->rod().positions()) : 0.0);
                });
            row("moved", [](const Board& b)
                {
                    if (b.released())
                        ImGui::Text("%.1f mm", 1e3 * shape::meanDeviation(b.routed, b.sim->rod().positions()));
                    else
                        ImGui::TextUnformatted("-");
                });
            row("max peg pen", [](const Board& b) { ImGui::Text("%.1f %% r", 100.0 * b.maxPegPen); });
            row("max clip pen", [](const Board& b) { ImGui::Text("%.1f %% r", 100.0 * b.maxClipPen); });
            row("max strain", [](const Board& b) { ImGui::Text("%.1f %%", 100.0 * b.maxStrain); });
            row("Newton iter", [](const Board& b) { ImGui::Text("%d", b.sim->lastReport().iterations); });
            row("not converged", [](const Board& b) { ImGui::Text("%d steps", b.notConverged); });
            ImGui::EndTable();
        }
    }

private:
    static constexpr double kSpacing = 0.22;  // distance between boards [m]

    struct Fixture
    {
        polyscope::SurfaceMesh* mesh;
        double height;  // of its top above the board [m]
    };

    struct Board
    {
        bool released() const { return routed.rows() > 0; }

        PlasticityPreset preset;
        glm::vec3 color;
        std::unique_ptr<Simulator> sim;
        MatX3 routed;  // shape just before the gripper opens (empty until then)

        // Worst values so far; penetration in cable radii.
        double maxPegPen = 0.0, maxClipPen = 0.0, maxStrain = 0.0;
        int notConverged = 0;

        polyscope::CurveNetwork* cable = nullptr;
        polyscope::CurveNetworkNodeScalarQuantity* restCurv = nullptr;
        std::vector<Fixture> fixtures;
        std::array<polyscope::SurfaceMesh*, 2> tipFingers{};
        std::array<polyscope::SurfaceMesh*, 2> tailFingers{};
        bool routedDrawn = false;
    };

    static const char* phaseName(double t, bool retracts)
    {
        if (t < kHarnessTimeline.routed)
            return "threading the pegs";
        if (t < kHarnessTimeline.pressed)
            return "pressing into the clip";
        if (t < kHarnessTimeline.released)
            return "holding";
        if (t < kHarnessTimeline.retracting || !retracts)
            return "released, held by pegs and clip";
        if (t < kHarnessTimeline.retracted)
            return "pegs and clip retracting";
        return "pegs and clip retracted, cable free";
    }

    static void percentOrDash(bool known, double fraction)
    {
        if (known)
            ImGui::Text("%.0f %%", 100.0 * fraction);
        else
            ImGui::TextUnformatted("-");
    }

    static void advance(Board& board)
    {
        Simulator& sim = *board.sim;
        if (!board.released() && sim.time() + sim.timeStep >= kHarnessTimeline.released)
            board.routed = sim.rod().positions();
        sim.step();

        const double r = sim.rod().material().radius;
        board.maxPegPen = std::max(board.maxPegPen, sim.maxPegPenetration() / r);
        board.maxClipPen = std::max(board.maxClipPen, sim.maxClipPenetration() / r);
        board.maxStrain = std::max(board.maxStrain, sim.rod().edgeStrains().cwiseAbs().maxCoeff());
        board.notConverged += !sim.lastReport().converged;
    }

    // Corners of a box with the given center, half extents and axes (rows of `axes`).
    static std::vector<Vec3> boxVertices(const Vec3& center, const Vec3& half, const Mat3& axes)
    {
        std::vector<Vec3> v;
        for (double x : {-1.0, 1.0})
            for (double y : {-1.0, 1.0})
                for (double z : {-1.0, 1.0})
                    v.push_back(center + axes.transpose() * half.cwiseProduct(Vec3(x, y, z)));
        return v;
    }

    static polyscope::SurfaceMesh* addBox(const std::string& name, const Vec3& center, const Vec3& half,
                                          const Mat3& axes, const glm::vec3& color)
    {
        const std::vector<std::array<size_t, 4>> faces = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                                                          {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
        auto* mesh = polyscope::registerSurfaceMesh(name, boxVertices(center, half, axes), faces);
        mesh->setSurfaceColor(color);
        return mesh;
    }

    static polyscope::SurfaceMesh* addPeg(const std::string& name, const Peg& peg)
    {
        constexpr int n = 48;
        std::vector<Vec3> v;
        std::vector<std::vector<size_t>> faces(2);
        for (int i = 0; i < n; ++i)
        {
            const double a = 2.0 * std::numbers::pi * i / n;
            const Vec3 rim = peg.center + peg.radius * Vec3(std::cos(a), std::sin(a), 0.0);
            v.push_back(rim - peg.halfHeight * Vec3::UnitZ());
            v.push_back(rim + peg.halfHeight * Vec3::UnitZ());
            const size_t b = 2 * i, next = 2 * ((i + 1) % n);
            faces.push_back({b, next, next + 1, b + 1});
            faces[0].push_back(2 * (n - 1 - i));
            faces[1].push_back(2 * i + 1);
        }
        auto* mesh = polyscope::registerSurfaceMesh(name, v, faces);
        mesh->setSurfaceColor({0.35, 0.40, 0.44});
        return mesh;
    }

    void addBoard(PlasticityPreset preset, double timeStep)
    {
        constexpr std::array<std::array<float, 3>, 3> colors = {
            {{0.16f, 0.47f, 0.84f}, {0.92f, 0.50f, 0.10f}, {0.10f, 0.62f, 0.42f}}};

        Board board;
        board.preset = preset;
        const auto& c = colors[static_cast<int>(preset)];
        board.color = glm::vec3(c[0], c[1], c[2]);

        const Vec3 offset(0.0, -kSpacing * boards_.size(), 0.0);
        SceneSettings s = settings;
        s.plasticityPreset = preset;
        board.sim = makeHarnessBoard(s, offset);
        board.sim->timeStep = timeStep;

        const std::string tag = std::string(" (") + plasticityPresetName(preset) + ")";
        const double r = settings.material.radius;
        board.cable = polyscope::registerCurveNetworkLine("cable" + tag, board.sim->rod().positions());
        board.cable->setRadius(r, false);
        board.cable->setColor(board.color);
        board.restCurv =
            board.cable->addNodeScalarQuantity("rest curvature [1/m]", board.sim->rod().restCurvatureMagnitudes());
        board.restCurv->setMapRange({0.0, 50.0});
        board.restCurv->setEnabled(colorByPlasticity);

        const Mat3 I = Mat3::Identity();
        // Thick enough for the pegs to sink into it without coming out underneath.
        addBox("board" + tag, offset + Vec3(-0.02, -0.01, -0.017), Vec3(0.83, 0.1, 0.017), I, {0.90, 0.91, 0.92});

        const ContactScene& scene = board.sim->contactScene();
        for (size_t k = 0; k < scene.pegs.size(); ++k)
            board.fixtures.push_back({addPeg("peg " + std::to_string(k + 1) + tag, scene.pegs[k]),
                                      scene.pegs[k].center.z() + scene.pegs[k].halfHeight});
        for (const UClip& uclip : scene.clips)
        {
            const contact::ClipGeometry clip(uclip);
            const std::string name = clip.retracts ? "clip " : "feed guide ";
            const glm::vec3 color = clip.retracts ? glm::vec3(0.55, 0.60, 0.66) : glm::vec3(0.25, 0.27, 0.30);
            for (size_t k = 0; k < clip.plates.size(); ++k)
            {
                const Vec3 center = clip.center + clip.axes.transpose() * clip.plates[k].center;
                const Vec3 half = clip.plates[k].half + Vec3::Constant(clip.wallRadius);
                auto* plate = addBox(name + std::to_string(k + 1) + tag, center, half, clip.axes, color);
                if (clip.retracts)
                    board.fixtures.push_back({plate, center.z() + half.z()});
            }
        }

        for (int side = 0; side < 2; ++side)
        {
            const std::string name = " finger " + std::to_string(side + 1) + tag;
            board.tipFingers[side] = addBox("tip" + name, Vec3::Zero(), Vec3::Ones(), I, {0.15, 0.15, 0.17});
            board.tailFingers[side] = addBox("tail" + name, Vec3::Zero(), Vec3::Ones(), I, {0.15, 0.15, 0.17});
        }
        boards_.push_back(std::move(board));
    }

    // Two fingers squeezing the cable. After the release they open and move up out of the way.
    void drawGripper(const Gripper& gripper, double time, const std::array<polyscope::SurfaceMesh*, 2>& fingers) const
    {
        const double r = settings.material.radius;
        const double sinceRelease = std::max(0.0, time - gripper.releaseTime());
        const double open = 0.008 * std::min(1.0, sinceRelease / 0.15);
        const double lift = 0.15 * std::max(0.0, sinceRelease - 0.15);

        const GripperWaypoint at = gripper.evaluate(time);
        Mat3 axes;
        axes.row(0) = Vec3(at.tangent.x(), at.tangent.y(), 0.0).normalized().transpose();
        axes.row(2) = Vec3::UnitZ().transpose();
        axes.row(1) = axes.row(2).cross(axes.row(0));
        const Vec3 half(0.005, 0.0015, 0.010);
        for (int side = 0; side < 2; ++side)
        {
            const Vec3 sideways = (side == 0 ? 1.0 : -1.0) * (r + half.y() + open) * axes.row(1).transpose();
            const Vec3 up(0.0, 0.0, half.z() - 0.8 * r + lift);
            fingers[side]->updateVertexPositions(boxVertices(at.position + sideways + up, half, axes));
            fingers[side]->setEnabled(lift < 0.06);
        }
    }

    void draw()
    {
        for (Board& board : boards_)
        {
            const Simulator& sim = *board.sim;
            board.cable->updateNodePositions(sim.rod().positions());
            if (board.restCurv)
                board.restCurv->updateData(sim.rod().restCurvatureMagnitudes());
            drawGripper(sim.grippers()[0], sim.time(), board.tipFingers);
            drawGripper(sim.grippers()[1], sim.time(), board.tailFingers);

            // The routed shape stays visible as a thin line to compare against.
            if (board.released() && !board.routedDrawn)
            {
                auto* line = polyscope::registerCurveNetworkLine(
                    std::string("routed shape (") + plasticityPresetName(board.preset) + ")", board.routed);
                line->setRadius(0.25 * settings.material.radius, false);
                line->setColor({0.1, 0.1, 0.1});
                board.routedDrawn = true;
            }

            // Retracting fixtures sink until only their top faces show. They are fully down at the
            // moment the simulation lets go of them, so the cable never sweeps through a peg.
            const double sinkTime = kHarnessTimeline.retracted - kHarnessTimeline.retracting;
            const double sink = std::isfinite(sim.contactScene().fixtureRetractTime)
                                    ? std::clamp((sim.time() - kHarnessTimeline.retracting) / sinkTime, 0.0, 1.0)
                                    : 0.0;
            for (const Fixture& fixture : board.fixtures)
                fixture.mesh->setPosition(glm::vec3(0.0f, 0.0f, static_cast<float>(-sink * (fixture.height - 2e-4))));
        }
    }

    std::vector<Board> boards_;
};
