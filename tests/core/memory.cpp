// Large arrays that several threads create or copy.
#include <smkov/base/parallel.h>
#include <smkov/base/row_major.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

void check(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

// Walks the axes one index at a time, with the first axis fastest in `in`.
std::vector<double> reference(const std::vector<double>& in, const std::vector<int>& dimensions) {
  std::vector<double> out(in.size());
  std::vector<int> index(dimensions.size(), 0);
  for (double& value : out) {
    std::size_t from = 0;
    for (std::size_t axis = dimensions.size(); axis-- > 0;) {
      from =
          from * static_cast<std::size_t>(dimensions[axis]) + static_cast<std::size_t>(index[axis]);
    }
    value = in[from];
    for (std::size_t axis = dimensions.size(); axis-- > 0;) {
      if (++index[axis] < dimensions[axis]) {
        break;
      }
      index[axis] = 0;
    }
  }
  return out;
}

void check_row_major() {
  // One below, at and above the tile of 16 rows, and sizes that use several threads.
  const std::vector<std::vector<int>> shapes = {
      {7},           {1, 5},         {15, 3},       {16, 3},
      {17, 3},       {33, 2, 5},     {4, 3, 2, 5},  {17, 1, 1},
      {1, 1, 9},     {121, 1200, 3}, {2, 70000, 2}, {700, 10, 5, 8},
      {5, 50000},    {16, 4096, 2},  {17, 4096, 2}, {3, 0, 2},
      {}};
  for (const auto& shape : shapes) {
    std::size_t count = 1;
    for (const int size : shape) {
      count *= static_cast<std::size_t>(size);
    }
    std::vector<double> in(count);
    for (std::size_t i = 0; i < count; ++i) {
      in[i] = static_cast<double>(i) + 1.0;
    }
    const std::vector<double> expected = reference(in, shape);
    for (const int threads : {1, 4}) {
      std::vector<double> out(count, -1.0);
      smkov::to_row_major(in.data(), shape, out.data(), threads);
      check(out == expected, "row-major copy");
    }
  }
  bool refused = false;
  try {
    double value = 0.0;
    smkov::to_row_major(&value, {-1, 1}, &value);
  } catch (const smkov::error&) {
    refused = true;
  }
  check(refused, "negative dimension");
}

void check_zeros() {
  // Around the size from which several threads take part, and around a page of 512 values.
  const std::size_t shared = smkov::threading::kParallelMinValues;
  for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{511}, shared - 1,
                                  shared, shared + 1, shared + 513, 4 * shared}) {
    for (const int threads : {1, 4}) {
      // Freed memory with other values in it must not show through.
      std::vector<double>(count, 7.0);
      const std::vector<double> zeros = smkov::threading::make_zeros(count, threads);
      check(zeros.size() == count, "size of the zeros");
      check(std::all_of(zeros.begin(), zeros.end(), [](double value) { return value == 0.0; }),
            "a value that is not zero");
      const std::vector<double> filled = smkov::threading::make_filled(count, 3.5, threads);
      check(filled.size() == count, "size of make_filled");
      check(std::all_of(filled.begin(), filled.end(), [](double value) { return value == 3.5; }),
            "a value that is not 3.5");
      const smkov::threading::ZeroedBuffer zbuf(count, threads);
      check(zbuf.size() == count, "size of ZeroedBuffer");
      check(std::all_of(zbuf.begin(), zbuf.end(), [](double value) { return value == 0.0; }),
            "ZeroedBuffer value is not zero");
    }
  }
  smkov::threading::ZeroedBuffer src(16, 1);
  smkov::threading::ZeroedBuffer dst(std::move(src));
  check(src.size() == 0 && src.data() == nullptr && src.empty(), "moved-from ZeroedBuffer empty");
  check(dst.size() == 16 && dst.data() != nullptr, "moved-to ZeroedBuffer owns data");
  smkov::threading::ZeroedBuffer assigned;
  assigned = std::move(dst);
  check(dst.size() == 0 && dst.data() == nullptr && dst.empty(), "move-assigned-from empty");
  check(assigned.size() == 16 && assigned.data() != nullptr, "move-assigned-to owns data");
}

}  // namespace

int main() {
  try {
    check_row_major();
    check_zeros();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("Checked row-major copies and zeros.");
  return 0;
}
