// Model topology and factor evaluation requests for a batch.

#ifndef SMKOV_DETAIL_BATCH_MODEL_H
#define SMKOV_DETAIL_BATCH_MODEL_H

#include <smkov/base/error.h>
#include <smkov/model/plan.h>
#include <smkov/model/cashflow_kind.h>
#include <smkov/cpu/solver.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace smkov {
namespace batch {

// One coordinate of a context: values laid out over `dims` (a subset of
// "b", "n", "k", the last fastest), with a key that identifies the values
// within the batch; `invariant` when the values do not depend on the batch's
// individuals; `share`, when set, the structure-level identity of a
// duration grid.
struct Coordinate {
  bool present = false;
  std::vector<std::string> dims;
  std::vector<double> v;
  std::string key;
  bool invariant = false;
  std::string share;
};

// Where expressions are evaluated: sizes over (b, n, k) and the time and
// duration coordinates.
struct Context {
  std::string id;
  int nb = 0;
  int nn = 0;
  int nk = 0;
  Coordinate t;
  Coordinate d;
};

// A context's signature: its id, sizes, and the axes and key of t and d.
// Two contexts of one batch with the same signature have the same
// coordinates; a host that keeps how it answered a request in a context
// (a recipe, a template) can find it again by signature in a later batch or
// solve of the same model structure. Coordinate keys identify values only
// within a batch, so whatever is kept must be computed again from the
// coordinates of the batch it is used in.
inline std::string signature(const Context& c) {
  const auto coord = [](const Coordinate& x) {
    if (!x.present)
      return std::string("|:");
    std::string s = "|";
    for (const std::string& d : x.dims)
      s += d;
    return s + ":" + x.key;
  };
  return c.id + "|" + std::to_string(c.nb) + "x" + std::to_string(c.nn) + "x" +
         std::to_string(c.nk) + coord(c.t) + coord(c.d);
}

// The expression slots of a ModelSpec.
enum Slot {
  EXIT_GRID = 0,    // exit hazard on the duration grid
  EXIT_POINT = 1,   // exit hazard along the initial point mass
  TASK_GRID = 2,    // payment on the duration grid (or the event's left grid)
  TASK_POINT = 3,   // payment along the point mass
  TASK_INFLOW = 4,  // payment of mass entering within the step
  TASK_CHAIN = 5,   // lump of mass chained within the step
  TASK_VALUE = 6,   // amount of a duration event
  ATT_WEIGHT = 7,   // weight of an attachment
  VIEW_MID = 8,     // view weight at mid step
  VIEW_LEFT = 9     // view weight at the left time of the step
};

// Whether an answer may defer values that vary over individuals, time and
// duration together to per-step buffers (the kernel's step-major path).
enum Dynamic { DYNAMIC_NONE = -1, DYNAMIC_HAZARD = 0, DYNAMIC_PAYMENT = 1 };

struct Request {
  int slot = 0;
  int owner = 0;  // the state of an exit; the task, attachment or view otherwise
  int index = 0;  // the exit's position among its state's exits; 0 otherwise
  int context = 0;
  int dynamic = DYNAMIC_NONE;
};

// The model of one batch, by index (smkov::plan's reduction and pruning
// already applied).
struct State {
  bool has_point = false;  // carries an initial point mass
  bool incoming = false;   // some kept exit leads into it
  std::vector<int> exit_target;
  // the initial point mass and its duration, one value or one per individual
  std::vector<double> mass;
  std::vector<double> d0;
};

// kind: STATE_RATE, TRANSITION_LUMP, SCHEDULED or DURATION (smkov/fused.h's
// task kinds, ModelSpec's TaskSpec::kind); input: the event input it reads
// (scheduled time or duration target), -1 for none.
struct Task {
  int kind = 0;
  int state = 0;
  int exit = -1;
  int input = -1;
};

struct Attachment {
  int task = 0;
  bool event = false;
  bool weighted = false;
};

struct View {
  bool weighted = false;
  bool terminal = false;
  std::vector<std::vector<int>> sources;
  std::vector<std::vector<double>> coeffs;
};

struct Model {
  std::vector<State> states;
  std::vector<Task> tasks;
  std::vector<Attachment> atts;
  std::vector<View> views;
};

// What assemble() takes besides the answers: the per-step buffers and
// compiled-row caches the binding made while answering, and how the solver
// runs.
struct Options {
  int n_dyn = 0;
  int n_cache = 0;
  int n_slots = 0;
  std::vector<int> slot_cache;
  bool need_density = false;
  bool whole = false;
  bool track_active = true;
  int slots = 1;
  int rec_mask = 0;
};

enum {
  TASK_STATE_RATE = model::STATE_RATE,
  TASK_TRANSITION_LUMP = model::TRANSITION_LUMP,
  TASK_SCHEDULED = model::SCHEDULED_EVENT,
  TASK_DURATION = model::DURATION_EVENT
};

}  // namespace batch
}  // namespace smkov

#endif  // SMKOV_DETAIL_BATCH_MODEL_H
