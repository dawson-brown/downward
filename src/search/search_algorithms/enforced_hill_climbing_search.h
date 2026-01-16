#ifndef SEARCH_ALGORITHMS_ENFORCED_HILL_CLIMBING_SEARCH_H
#define SEARCH_ALGORITHMS_ENFORCED_HILL_CLIMBING_SEARCH_H

#include "../evaluation_context.h"
#include "../open_list.h"
#include "../search_algorithm.h"
#include "../utils/rng.h"
#include "../utils/rng_options.h"

#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace plugins {
class Options;
}

namespace enforced_hill_climbing_search {

/*
  Enforced hill-climbing.
*/
class EnforcedHillClimbingSearch : public SearchAlgorithm {
    
    std::shared_ptr<Evaluator> evaluator;

    int current_best_h;
    std::vector<std::pair<OperatorID, StateID>> plan_so_far;

    /**
     * this will take improver, and depth, follow the parent pointers back depth+1
     * times, and then add that path to the end of plan_so_far, and get the states along it
     * into the global state_registry
     */
    void extend_plan_so_far(State &improver, int depth, SearchSpace &ehc_space);

protected:
    virtual void initialize() override;
    virtual SearchStatus step() override;

public:
    EnforcedHillClimbingSearch(
        const std::shared_ptr<Evaluator> &h,
        OperatorCost cost_type, int bound, double max_time,
        const std::string &description, utils::Verbosity verbosity);

    virtual void print_statistics() const override;
};
}

#endif