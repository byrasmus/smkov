// The smkov engine used directly from C++, without any language binding.
//
// Two states, alive (0) and dead (1), with a constant mortality mu. Everyone
// starts alive at duration zero, so the probability of being alive after
// time t is exp(-mu * t); the program checks the solver against that formula.
//
//   cmake -S . -B build
//   cmake --build build && ctest --test-dir build

#include <smkov/cpu/fused.h>  // Also verify the fused header in standalone builds.
#include <smkov/cpu/solver.h>

#include <cmath>
#include <cstdio>

int main() {
  const double mu = 0.03;
  const int steps = 400;
  const int record_every = 40;
  const double h = 0.1;

  // the hazard: one value for every individual, step and duration
  smkov::FactorSpec hazard;
  hazard.v = &mu;
  hazard.len = 1;

  smkov::ModelSpec m;
  m.B = 1;
  m.S = 2;
  m.Kr = m.Wt = 1;
  m.N = steps;
  m.h = h;
  m.states.resize(2);
  m.states[0].has_point = true;  // the initial mass sits at duration zero
  smkov::ExitSpec death;
  death.target = 1;
  death.point.terms = {{hazard}};
  m.states[0].exits = {death};
  m.states[1].incoming = true;
  m.whole = true;
  m.record_every = record_every;
  m.rec_mask = 1;  // state occupancy
  const double init[2] = {1.0, 0.0};
  m.point_init = init;
  m.point_init_len = 2;
  m.init_sb = 1;
  m.init_ss = 1;

  smkov::Solver solver(m);
  for (int th : {1, 4}) {
    smkov::solve_whole(solver, th, nullptr, [] {});

    // (time, individual, state), column-major
    const std::vector<double>& occupancy = smkov::recorded(solver, 0);
    const int T = steps / record_every + 1;
    double worst = 0.0;
    for (int r = 0; r < T; ++r) {
      const double t = r * record_every * h;
      const double alive = occupancy[r];
      const double dead = occupancy[r + T];
      const double exact = std::exp(-mu * t);
      worst = std::fmax(worst, std::fabs(alive - exact) / exact);
      worst = std::fmax(worst, std::fabs(alive + dead - 1.0));
      if (th == 1)
        std::printf("t = %5.1f  alive = %.15f  exact = %.15f\n", t, alive, exact);
    }
    std::printf("threads = %d  largest relative error: %.3g\n", th, worst);
    if (!(worst < 1e-12))
      return 1;
  }
  return 0;
}
