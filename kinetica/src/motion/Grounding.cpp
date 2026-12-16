#include "Kinetica/motion/Grounding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hm::motion {

Grounding groundBody(const std::vector<double>& times, const std::vector<double>& lowest,
                     const std::vector<bool>& onGround, const GroundingSettings& settings) {
    const std::size_t n = times.size();
    if (n == 0 || lowest.size() != n || onGround.size() != n)
        throw std::invalid_argument("Grounding needs one time, height and contact flag per frame");
    for (std::size_t t = 0; t < n; ++t)
        if (!std::isfinite(times[t]) || !std::isfinite(lowest[t]) || (t && !(times[t] > times[t - 1])))
            throw std::invalid_argument("Grounding needs finite heights and increasing times");
    Grounding out;
    std::vector<double> planted;
    for (std::size_t t = 0; t < n; ++t)
        if (onGround[t]) planted.push_back(lowest[t]);
    if (planted.empty()) {
        out.floor = *std::min_element(lowest.begin(), lowest.end());
    } else {
        std::sort(planted.begin(), planted.end());
        out.floor = planted[planted.size() / 2];
    }
    out.shift.assign(n, 0.0);
    std::size_t t = 0;
    while (t < n) {
        if (lowest[t] - out.floor <= settings.tolerance) {
            ++t;
            continue;
        }
        const std::size_t a = t;
        while (t < n && lowest[t] - out.floor > settings.tolerance) ++t;
        const std::size_t b = t - 1;
        // The flight runs from the last frame on the ground to the next one
        // (or, at either end of the clip, one frame beyond the spell).
        const double dt0 = a > 0 ? times[a] - times[a - 1] : (n > 1 ? times[1] - times[0] : 0.0);
        const double dt1 = b + 1 < n ? times[b + 1] - times[b] : dt0;
        const double start = times[a] - dt0, end = times[b] + dt1;
        const double flight = end - start;
        const bool believed = flight <= settings.longestFlightS;
        if (!believed) out.rejected.emplace_back(a, b);
        for (std::size_t k = a; k <= b; ++k) {
            const double tau = times[k] - start;
            const double arc = believed ? settings.gravity * tau * (flight - tau) / 2 : 0.0;
            const double excess = lowest[k] - out.floor - settings.tolerance - arc;
            if (excess > 0) out.shift[k] = -excess;
        }
    }
    return out;
}

} // namespace hm::motion
