#pragma once

#include "Kinetica/core/Types.h"
#include "Kinetica/signal/OutlierFilter.h"
#include "Kinetica/signal/SavitzkyGolay.h"
#include "Kinetica/signal/ButterworthFilter.h"
#include "Kinetica/signal/QuaternionSmoother.h"
#include "Kinetica/signal/FootContactFilter.h"
#include <vector>

namespace hm::signal {

struct SignalPipelineConfig {
    bool enableOutlierFilter = true;
    bool enableSavitzkyGolay = true;
    bool enableButterworth = true;
    bool enableQuaternionSmoothing = true;
    bool enableFootContact = true;

    OutlierFilterConfig outlierConfig;
    SavitzkyGolayConfig sgConfig;
    ButterworthConfig butterworthConfig;
    QuaternionSmootherConfig quatConfig;
    FootContactConfig footConfig;
};

class SignalPipeline {
public:
    explicit SignalPipeline(const SignalPipelineConfig& config = {});
    ~SignalPipeline();

    // Process entire sequence in-place, chaining all enabled filters
    void process(std::vector<SkeletonFrame>& frames);

    // Enable/disable individual stages
    void setStageEnabled(const std::string& stageName, bool enabled);

private:
    SignalPipelineConfig config_;
    OutlierFilter outlierFilter_;
    SavitzkyGolay savitzkyGolay_;
    ButterworthFilter butterworth_;
    QuaternionSmoother quatSmoother_;
    FootContactFilter footContact_;
};

} // namespace hm::signal
