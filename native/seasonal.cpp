// The Python wrapper validates bounds and passes contiguous float64 panels.
#include <algorithm>
#include <cstddef>
#include <vector>

using std::size_t;

namespace {
struct Rank {
    size_t lo, hi;
    double f;

    Rank(size_t n, double p) {
        const double rank = (n - 1) * p;
        lo = static_cast<size_t>(rank);
        hi = std::min(lo + 1, n - 1);
        f = rank - lo;
    }

    double interpolate(const double* sorted) const {
        const double a = sorted[lo], b = sorted[hi];
        return f < 0.5 ? a + (b - a) * f : b - (b - a) * (1.0 - f);
    }
};

// Replace one observation, moving only the elements between the two ranks.
// When several values tie, evicting any one copy gives the same multiset.
void replace(double* x, size_t n, double oldest, double incoming) {
    size_t i = std::lower_bound(x, x + n, oldest) - x;
    while (i + 1 < n && x[i + 1] < incoming) {
        x[i] = x[i + 1];
        ++i;
    }
    while (i > 0 && x[i - 1] > incoming) {
        x[i] = x[i - 1];
        --i;
    }
    x[i] = incoming;
}
}  // namespace

extern "C" int weekday_quantiles(const double* values, size_t days, size_t atms,
                                 size_t start, size_t weeks, double* out) noexcept {
    const Rank ranks[] = {{weeks, 0.1}, {weeks, 0.5}, {weeks, 0.9}};
    try {
        // Walk one weekday at a time to reuse a single sorted window per ATM.
        std::vector<double> scratch(atms * weeks);
        for (size_t first = start; first < std::min(start + 7, days); ++first) {
            for (size_t t = first; t < days; t += 7) {
                for (size_t j = 0; j < atms; ++j) {
                    double* x = scratch.data() + j * weeks;
                    if (t == first) {
                        for (size_t k = 0; k < weeks; ++k) {
                            x[k] = values[(t - 7 * (k + 1)) * atms + j];
                        }
                        std::sort(x, x + weeks);
                    } else {
                        replace(x, weeks, values[(t - 7 * (weeks + 1)) * atms + j],
                                values[(t - 7) * atms + j]);
                    }
                    double* target = out + ((t - start) * atms + j) * 3;
                    for (size_t k = 0; k < 3; ++k) {
                        target[k] = ranks[k].interpolate(x);
                    }
                }
            }
        }
        return 0;
    } catch (...) {
        return 1;  // Never propagate a C++ exception through ctypes.
    }
}
