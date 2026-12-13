#include "kokkos-execution/graph.hpp"

#include "kokkos-execution/utils/ignore_warnings.hpp"
PRAGMA_DIAGNOSTIC_PUSH
KOKKOS_EXECUTION_STDEXEC_PRAGMA_DIAGNOSTIC_IGNORED
#include "exec/fork_join.hpp"
#include "exec/static_thread_pool.hpp"
PRAGMA_DIAGNOSTIC_POP

#include "kokkos-utils/tests/scoped/ExecutionSpace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

/**
 * @addtogroup examples
 *
 * @example examples/example_smoke.cpp
 *
 * A fluid simulation of buoyant smoke with @c Kokkos::Graph
 * ---------------------------------------------------------
 *
 * @cite stam-stable-fluids
 *
 * A column of hot smoke rises in a box. This is Jos Stam's "stable fluids", plus buoyancy and
 * vorticity confinement (which puts back the small swirls that numerical diffusion smears out).
 * One time step is a small DAG of kernels, which every step builds and replays as 5 graphs:
 *
 * @verbatim
 *  Graph 1 (fork):   schedule | inject density | inject heat | buoyancy ------------\
 *                                                                                    when_all
 *                    schedule | inject velocity | curl | vorticity confinement -----/
 *
 *  Graph 2 (chain):  schedule | apply forces
 *
 *  Graph 3 (fork):   schedule | advect u -- \
 *                                             when_all
 *                    schedule | advect v -- /
 *
 *  Graph 4 (chain):  schedule | divergence | jacobi 0 | ... | jacobi K-1 | subtract gradient | walls
 *
 *  Graph 5 (fork):   schedule | advect smoke | decay -- \
 *                                                        when_all
 *                    schedule | advect heat  | decay -- /
 * @endverbatim
 *
 * The branches of a fork are independent: they read and write different fields, so they become
 * sibling nodes of the graph and may run concurrently. A branch may itself be a chain.
 *
 * A @c stdexec::when_all creates its own graph, and is the last sender of that graph. The next
 * stage is therefore a second graph, chained on the host. Hence the alternation of forks and
 * chains above: it is exactly the shape that a fork inside a chain would let us fuse into one.
 *
 * Run it without arguments for a short test run that prints the last frame, or with @c --animate
 * for an endless animation in the terminal (Ctrl-C to quit).
 */

namespace Examples {

//! The computational domain is a square grid whose side is made of @ref num_cells cells.
struct Domain {
    //! @todo Make it unsigned.
    static constexpr int num_cells = 64;
    //! @todo Make it unsigned.
    static constexpr int cells_count = num_cells * num_cells;
};

static_assert(Domain::num_cells % 2 == 0, "the console draws two rows per character");

//! Pressure solver.
struct PressureSolver {
    //! @todo Make it unsigned.
    static constexpr int num_iters = 20;

    static_assert(num_iters > 0);
};

inline constexpr float DT = 1.f;
inline constexpr float MAX_SPEED = 6.f; //!< Safety clamp, in cells per step.
inline constexpr float BUOYANCY = 0.07f;
inline constexpr float CONFINEMENT = 0.35f; //!< Vorticity confinement strength.

inline constexpr std::string_view RAMP = " .:-=+*#%@";

KOKKOS_INLINE_FUNCTION constexpr auto clamp_index(const int i) noexcept -> int {
    return i < 0 ? 0 : (i >= Domain::num_cells ? Domain::num_cells - 1 : i);
}

//! Value of @p q at row @p y and column @p x. Outside of the box, the values of the edge are repeated.
template <typename Field>
KOKKOS_INLINE_FUNCTION auto at(const Field& q, const int y, const int x) noexcept -> float {
    return q(clamp_index(y), clamp_index(x));
}

//! Bilinear interpolation of @p q at the position (@p x, @p y).
template <typename Field>
KOKKOS_INLINE_FUNCTION auto sample(const Field& q, float x, float y) noexcept -> float {
    constexpr float hi = Domain::num_cells - 1.001f;
    x = x < 0.f ? 0.f : (x > hi ? hi : x);
    y = y < 0.f ? 0.f : (y > hi ? hi : y);
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    return (1.f - fx) * (1.f - fy) * q(x0, y0) + fx * (1.f - fy) * q(x0 + 1, y0) + (1.f - fx) * fy * q(x0, y0 + 1)
         + fx * fy * q(x0 + 1, y0 + 1);
}

//! Soft blob of smoke at the bottom of the box, centered on column @p cx.
KOKKOS_INLINE_FUNCTION auto source_weight(const int x, const int y, const float cx) noexcept -> float {
    const float w = 1.f - std::abs(static_cast<float>(x) - cx) / 4.f;
    return y > Domain::num_cells - 8 ? (w < 0.f ? 0.f : (w > 1.f ? 1.f : w)) : 0.f;
}

//! The source wanders sideways, so that the plume never settles.
inline auto source_column(const int t) noexcept -> float {
    return static_cast<float>(Domain::num_cells / 2.0 + 6.0 * std::sin(0.045 * t) + 3.0 * std::sin(0.13 * t + 1.0));
}

//! Graph 1, branch 1: add smoke or heat at the source.
template <typename FieldType>
struct InjectScalar {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType q;
    typename FieldType::value_type cx;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        q(index_x, index_y) = std::max(q(index_x, index_y), source_weight(index_x, index_y, cx));
    }
};

//! Graph 1, branch 2: kick the smoke upwards at the source (up is -y).
template <typename FieldType>
struct InjectVelocity {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType v;
    float cx;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        v(index_x, index_y) -= 0.8f * source_weight(index_x, index_y, cx);
    }
};

//! Graph 1, branch 1: hot and dense smoke rises. Writes the vertical force.
template <typename FieldType>
struct Buoyancy {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType d;
    FieldType temperature;
    FieldType by;

    typename FieldType::value_type strength;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        by(index_x, index_y) = -strength * (0.5f * d(index_x, index_y) + temperature(index_x, index_y));
    }
};

//! Graph 1, branch 2: vorticity omega = dv/dx - du/dy.
template <typename FieldType>
struct Curl {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType u;
    FieldType v;
    FieldType omega;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        omega(index_x, index_y) = 0.5f
                                * ((at(v, index_x + 1, index_y + 1) - at(v, index_x - 1, index_y))
                                   - (at(u, index_x, index_y + 1) - at(u, index_x, index_y - 1)));
    }
};

/**
 * Graph 1, branch 2: vorticity confinement (Fedkiw, Stam, Jensen 2001).
 *
 * With N = grad|omega| / |grad|omega||, the force is eps * (N_y * omega, -N_x * omega).
 */
template <typename FieldType>
struct Confinement {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType omega;
    FieldType fx;
    FieldType fy;

    typename FieldType::value_type eps;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        const float gx = 0.5f * (std::abs(at(omega, index_x + 1, index_y)) - std::abs(at(omega, index_x - 1, index_y)));
        const float gy = 0.5f * (std::abs(at(omega, index_x, index_y + 1)) - std::abs(at(omega, index_x, index_y - 1)));
        const float norm = std::sqrt(gx * gx + gy * gy) + 1e-6f;
        fx(index_x, index_y) = eps * (gy / norm) * omega(index_x, index_y);
        fy(index_x, index_y) = -eps * (gx / norm) * omega(index_x, index_y);
    }
};

//! Graph 2: join the forces of both branches of graph 1 into the velocity.
template <typename FieldType>
struct ApplyForces {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType u;
    FieldType v;
    FieldType fx;
    FieldType fy;
    FieldType by;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        u(index_x, index_y) = std::clamp(u(index_x, index_y) + DT * fx(index_x, index_y), -MAX_SPEED, MAX_SPEED);
        v(index_x, index_y) =
            std::clamp(v(index_x, index_y) + DT * (fy(index_x, index_y) + by(index_x, index_y)), -MAX_SPEED, MAX_SPEED);
    }
};

//! Graphs 3 and 5: semi-Lagrangian advection of @c q (look where the fluid came from), written to @c out.
template <typename FieldType>
struct Advect {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType q;
    FieldType out;
    FieldType u;
    FieldType v;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        out(index_x, index_y) = sample(
            q,
            static_cast<float>(index_x) - DT * u(index_x, index_y),
            static_cast<float>(index_y) - DT * v(index_x, index_y));
    }
};

//! Graph 4, step 1 of the projection: how much the velocity diverges.
template <typename FieldType>
struct Divergence {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType u;
    FieldType v;
    FieldType div;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        div(index_x, index_y) = 0.5f
                              * ((at(u, index_x + 1, index_y) - at(u, index_x - 1, index_y))
                                 + (at(v, index_x, index_y + 1) - at(v, index_x, index_y - 1)));
    }
};

//! Graph 4, first Jacobi iteration of the pressure solve. The pressure starts from zero.
template <typename FieldType>
struct JacobiFirst {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType div;
    FieldType p_out;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        p_out(index_x, index_y) = -0.25f * div(index_x, index_y);
    }
};

//! Graph 4, other Jacobi iterations. Ping-pong between two pressure fields.
template <typename FieldType>
struct Jacobi {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType p_in;
    FieldType div;
    FieldType p_out;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        p_out(index_x, index_y) = 0.25f
                                * (at(p_in, index_x - 1, index_y) + at(p_in, index_x + 1, index_y)
                                   + at(p_in, index_x, index_y - 1) + at(p_in, index_x, index_y + 1)
                                   - div(index_x, index_y));
    }
};

//! Graph 4: remove the divergent part of the velocity.
template <typename FieldType>
struct SubtractGradient {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType p;
    FieldType u;
    FieldType v;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        u(index_x, index_y) -= 0.5f * (at(p, index_x + 1, index_y) - at(p, index_x - 1, index_y));
        v(index_x, index_y) -= 0.5f * (at(p, index_x, index_y + 1) - at(p, index_x, index_y - 1));
    }
};

//! Graph 4: no flow through the walls.
template <typename FieldType>
struct Walls {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType u;
    FieldType v;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        if (index_x == 0 || index_x == Domain::num_cells - 1)
            u(index_x, index_y) = 0.f;
        if (index_y == 0 || index_y == Domain::num_cells - 1)
            v(index_x, index_y) = 0.f;
    }
};

/**
 * Graph 5: let the scalar fade, and drain it through the top and the sides of the box.
 *
 * Without that sponge, the smoke piles up against the walls.
 */
template <typename FieldType>
struct Decay {
    static_assert(Kokkos::is_view_v<FieldType> && FieldType::rank() == 2);

    FieldType q;

    typename FieldType::value_type rate;

    template <std::integral IndexType>
    KOKKOS_FUNCTION void operator()(const IndexType index_x, const IndexType index_y) const noexcept {
        const int edge = std::min(std::min(index_x, Domain::num_cells - 1 - index_x), index_y);
        const float ramp = std::min(static_cast<float>(edge) / 6.f, 1.f);
        q(index_x, index_y) *= rate * (0.7f + 0.3f * ramp);
    }
};

//! Two rows of the grid per text row, since a character is about twice as tall as wide.
template <typename HostField>
inline auto render(const HostField& d) -> std::string {
    std::string frame;
    for (int y = 0; y < Domain::num_cells; y += 2) {
        for (int x = 0; x < Domain::num_cells; ++x) {
            const float density = 0.5f * (d(x, y) + d(x, y + 1));
            const int i = std::clamp(
                static_cast<int>(density * static_cast<float>(RAMP.size())), 0, static_cast<int>(RAMP.size()) - 1);
            frame += RAMP[static_cast<std::size_t>(i)];
        }
        frame += '\n';
    }
    return frame;
}

// END_PURE

template <Kokkos::ExecutionSpace Exec>
struct Smoke : public Kokkos::utils::tests::scoped::ExecutionSpace<Exec> {
   public:
    using base_t = Kokkos::utils::tests::scoped::ExecutionSpace<Exec>;
    using policy_t = Kokkos::RangePolicy<Exec>;
    using md_policy_t = Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>;

    using field_t = Kokkos::View<float[Domain::num_cells][Domain::num_cells], Exec>;

    using inject_scalar_t = InjectScalar<field_t>;
    using inject_velocity_t = InjectVelocity<field_t>;
    using buoyancy_t = Buoyancy<field_t>;
    using curl_t = Curl<field_t>;
    using confinement_t = Confinement<field_t>;
    using apply_forces_t = ApplyForces<field_t>;
    using advect_t = Advect<field_t>;
    using divergence_t = Divergence<field_t>;
    using jacobi_first_t = JacobiFirst<field_t>;
    using jacobi_t = Jacobi<field_t>;
    using subtract_gradient_t = SubtractGradient<field_t>;
    using walls_t = Walls<field_t>;
    using decay_t = Decay<field_t>;

   public:
    Smoke()
        : base_t()
        // some of these can probably be WithoutInitialize
        , u{Kokkos::view_alloc(this->exec, "u")}
        , v{Kokkos::view_alloc(this->exec, "v")}
        , d{Kokkos::view_alloc(this->exec, "smoke")}
        , temp{Kokkos::view_alloc(this->exec, "heat")}
        , u_next{Kokkos::view_alloc(this->exec, "u_next")}
        , v_next{Kokkos::view_alloc(this->exec, "v_next")}
        , d_next{Kokkos::view_alloc(this->exec, "smoke_next")}
        , temp_next{Kokkos::view_alloc(this->exec, "heat_next")}
        , by{Kokkos::view_alloc(this->exec, "buoyancy")}
        , fx{Kokkos::view_alloc(this->exec, "confinement_x")}
        , fy{Kokkos::view_alloc(this->exec, "confinement_y")}
        , omega{Kokkos::view_alloc(this->exec, "vorticity")}
        , div{Kokkos::view_alloc(this->exec, "divergence")}
        , p_a{Kokkos::view_alloc(this->exec, "pressure_a")}
        , p_b{Kokkos::view_alloc(this->exec, "pressure_b")} {
        //! The graphs are submitted on the default execution space instance: wait for the views to be ready.
        this->exec.fence();
    }

    //! Advance the simulation by one time step, as 5 graphs. See the description at the top of this file.
    void step(const int t) {
        const float cx = source_column(t);

        const Kokkos::Execution::GraphContext<Exec> gctx{this->exec};

        //! Every graph starts from a schedule sender.
        const auto start = [&] {
            return stdexec::schedule(gctx.get_scheduler());
        };

        //! One node: a @c parallel_for over all the cells.
        const auto cells = [](std::string label, auto functor) {
            return Kokkos::Execution::parallel_for(
                std::move(label), md_policy_t({0, 0}, {Domain::num_cells, Domain::num_cells}), std::move(functor));
        };

        const auto mdrange = md_policy_t({0, 0}, {Domain::num_cells, Domain::num_cells});

        // Graph 1 (fork). Branch 1 works on the smoke and heat, branch 2 on the velocity.
        auto smoke_heat = stdexec::schedule(gctx.get_scheduler())
                        | Kokkos::Execution::parallel_for("inject smoke", mdrange, inject_scalar_t{.q = d, .cx = cx})
                        | Kokkos::Execution::parallel_for("inject heat", mdrange, inject_scalar_t{.q = temp, .cx = cx})
                        | Kokkos::Execution::parallel_for(
                              "buoyancy",
                              mdrange,
                              buoyancy_t{.d = d, .temperature = temp, .by = by, .strength = BUOYANCY});
        auto velocity = stdexec::schedule(gctx.get_scheduler())
                      | Kokkos::Execution::parallel_for("inject velocity", mdrange, inject_velocity_t{.v = v, .cx = cx})
                      | Kokkos::Execution::parallel_for("curl", mdrange, curl_t{.u = u, .v = v, .omega = omega})
                      | Kokkos::Execution::parallel_for(
                            "vorticity confinement",
                            mdrange,
                            confinement_t{.omega = omega, .fx = fx, .fy = fy, .eps = CONFINEMENT});

        auto graph_1 = stdexec::when_all(std::move(smoke_heat), std::move(velocity));

        stdexec::sync_wait(std::move(graph_1));

        // Graph 2 (chain). The join of the two branches: both forces act on the velocity.
        auto graph_2 = stdexec::schedule(gctx.get_scheduler())
                     | Kokkos::Execution::parallel_for(
                           "apply forces", mdrange, apply_forces_t{.u = u, .v = v, .fx = fx, .fy = fy, .by = by});

        stdexec::sync_wait(std::move(graph_2));

        // Graph 3 (fork). Both components are advected by the old velocity, hence the two output fields.
        stdexec::sync_wait(
            stdexec::when_all(
                stdexec::schedule(gctx.get_scheduler())
                    | Kokkos::Execution::parallel_for(
                        "advect u", mdrange, advect_t{.q = u, .out = u_next, .u = u, .v = v}),
                stdexec::schedule(gctx.get_scheduler())
                    | Kokkos::Execution::parallel_for(
                        "advect v", mdrange, advect_t{.q = v, .out = v_next, .u = u, .v = v})));
        std::swap(u, u_next);
        std::swap(v, v_next);

        // Graph 4 (chain). Make the velocity divergence free. The Jacobi iterations are strictly sequential.
        const auto pressure = [&](const std::size_t j) -> const field_t& {
            return j % 2 == 0 ? p_a : p_b;
        };

        const auto projection = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return ((start() | cells("divergence", divergence_t{.u = u, .v = v, .div = div})
                     | cells("jacobi 0", jacobi_first_t{.div = div, .p_out = pressure(0)}))
                    | ...
                    | cells(
                        std::format("jacobi {}", Is + 1),
                        jacobi_t{.p_in = pressure(Is), .div = div, .p_out = pressure(Is + 1)}))
                 | cells(
                       "subtract gradient",
                       subtract_gradient_t{.p = pressure(PressureSolver::num_iters - 1), .u = u, .v = v})
                 | cells("walls", walls_t{.u = u, .v = v});
        };
        stdexec::sync_wait(projection(std::make_index_sequence<PressureSolver::num_iters - 1>{}));

        // Graph 5 (fork). Smoke and heat are advected by the final velocity, then fade.
        stdexec::sync_wait(
            stdexec::when_all(
                start() | cells("advect smoke", advect_t{.q = d, .out = d_next, .u = u, .v = v})
                    | cells("decay smoke", decay_t{.q = d_next, .rate = 0.995f}),
                start() | cells("advect heat", advect_t{.q = temp, .out = temp_next, .u = u, .v = v})
                    | cells("decay heat", decay_t{.q = temp_next, .rate = 0.985f})));
        std::swap(d, d_next);
        std::swap(temp, temp_next);
    }

    //! The picture of the smoke, one text row per two grid rows.
    auto frame() const -> std::string {
        return render(Kokkos::create_mirror_view_and_copy(d));
    }

    //! Check that the simulation did not blow up, and that there is still some smoke.
    void check() const {
        const auto host = Kokkos::create_mirror_view_and_copy(d);
        float total = 0.f;
        for (int y = 0; y != Domain::num_cells; ++y)
            for (int x = 0; x != Domain::num_cells; ++x)
                total += host(y, x);
        if (!std::isfinite(total) || total < 1.f)
            throw std::runtime_error(std::format("The smoke is gone (total density {}).", total));
    }

   protected:
    field_t u, v, d, temp;
    field_t u_next, v_next, d_next, temp_next;
    field_t by, fx, fy, omega, div;
    field_t p_a, p_b;
};

inline volatile std::sig_atomic_t interrupted = 0;

} // namespace Examples

int main(int argc, char* argv[]) {
    const Kokkos::ScopeGuard guard{argc, argv};
    {
        Examples::Smoke<EXAMPLE_EXECUTION_SPACE> smoke{};

        if (argc > 1 && std::string_view{argv[1]} == "--animate") {
            // use a stop token ?
            std::signal(SIGINT, [](int) { Examples::interrupted = 1; });

            std::fputs("\x1b[?25l\x1b[2J", stdout); // Hide the cursor, clear the screen.
            auto deadline = std::chrono::steady_clock::now();
            // use a repeat until?
            for (int t = 0; !Examples::interrupted; t += 2) {
                smoke.step(t);
                smoke.step(t + 1);
                const std::string frame = smoke.frame();
                std::printf(
                    "\x1b[H%s%-*s\n",
                    frame.c_str(),
                    Examples::Domain::num_cells,
                    std::format("step {} | Ctrl-C to quit", t + 2).c_str()); // NOLINT(modernize-use-std-print)
                std::fflush(stdout);
                deadline += std::chrono::milliseconds(33);
                std::this_thread::sleep_until(deadline);
            }
            std::fputs("\x1b[?25h\n", stdout); // Give the cursor back.
        } else {
            constexpr int steps = 240;
            for (int t = 0; t != steps; ++t)
                smoke.step(t);

            std::printf(
                "%s\nSmoke after %d steps, each one a DAG of 5 graphs.\n",
                smoke.frame().c_str(),
                steps); // NOLINT(modernize-use-std-print)
            smoke.check();
        }
    }
    return EXIT_SUCCESS;
}
