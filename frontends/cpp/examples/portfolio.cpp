#include <smkov/solve/solve.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace model = smkov::model;

namespace {

struct Person {
  double age;
  double salary;
};

constexpr std::array<Person, 3> kPortfolio{{{30, 4e5}, {45, 5e5}, {60, 6e5}}};

void print_summary(const model::Result& result) {
  const auto& occupancy = result.at("occupancy").arrays.at(0);
  const auto& yearly = result.at("yearly").arrays;
  const auto& pv = result.at("pv").arrays.at(0);
  const std::size_t records = result.times.size();
  const std::size_t years = records - 1;
  const std::size_t individuals = pv.values.size();

  std::cout << "individual";
  for (const auto& state : result.states) {
    std::cout << ',' << state;
  }
  std::cout << ",yearly_cashflow,present_value\n" << std::setprecision(17);
  for (std::size_t person = 0; person < individuals; ++person) {
    std::cout << person + 1;
    for (std::size_t state = 0; state < result.states.size(); ++state) {
      const std::size_t index = (person + state * individuals) * records + records - 1;
      std::cout << ',' << occupancy.values.at(index);
    }
    double cashflow = 0;
    for (const auto& component : yearly) {
      cashflow += component.values.at(person * years + years - 1);
    }
    std::cout << ',' << cashflow << ',' << pv.values.at(person) << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  using model::Function;
  const model::Transition onset{"healthy", "disabled"};
  const model::Transition healthy_death{"healthy", "dead"};
  const model::Transition recovery{"disabled", "healthy"};
  const model::Transition disabled_death{"disabled", "dead"};

  try {
    const Function onset_rate(
        [](double time, double, int i) {
          return 0.0004 * std::exp(0.06 * (kPortfolio[i].age + time - 20));
        },
        Function::time | Function::individual);
    const Function healthy_death_rate(
        [](double time, double, int i) {
          return 0.00005 * std::exp(0.09 * (kPortfolio[i].age + time - 20));
        },
        Function::time | Function::individual);
    const Function recovery_rate(
        [](double, double duration, int) { return 0.8 * std::exp(-0.7 * duration) + 0.05; },
        Function::duration);
    const Function disabled_death_rate([](double time, double duration, int i) {
      return 0.0002 * std::exp(0.08 * (kPortfolio[i].age + time - 20)) *
             (1 + 0.5 * std::exp(-duration));
    });
    const model::Model disability({"healthy", "disabled", "dead"},
                                  {onset, healthy_death, recovery, disabled_death},
                                  {{onset, onset_rate},
                                   {healthy_death, healthy_death_rate},
                                   {recovery, recovery_rate},
                                   {disabled_death, disabled_death_rate}});

    const Function premium([](double, double, int i) { return -0.05 * kPortfolio[i].salary; },
                           Function::individual);
    const Function benefit([](double, double duration,
                              int i) { return 0.6 * kPortfolio[i].salary * (duration >= 0.25); },
                           Function::duration | Function::individual);
    const Function claim([](double, double, int i) { return 2 * kPortfolio[i].salary; },
                         Function::individual);
    model::Cashflows flows;
    flows.components = {
        {"premium", model::STATE_RATE, {{std::string("healthy"), premium, {}, ""}}},
        {"benefit", model::STATE_RATE, {{std::string("disabled"), benefit, {}, ""}}},
        {"death", model::TRANSITION_LUMP, {{healthy_death, claim, {}, ""}}}};

    model::SolveRequest request;
    request.initial = {{"healthy"}};
    request.grid.horizon = 30;
    request.grid.steps_per_unit = 12;
    request.grid.record_every = 12;
    request.individuals = static_cast<int>(kPortfolio.size());
    request.outputs = {model::ProbabilityOutput{"occupancy"},
                       model::CashflowOutput{"yearly", model::VIEW_RAW_ALL, {}},
                       model::present_value("pv", 0.02)};
    if (argc == 2 && std::string(argv[1]) == "--aggregate") {
      request.aggregation = model::Aggregation{{2, 1, 3}};
    }
    const auto plan = model::prepare_projection(disability, request, flows);
    const auto result = model::solve_prepared(plan, disability, request, flows);
    print_summary(result);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
