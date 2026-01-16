#include "enforced_hill_climbing_search.h"

#include "../algorithms/ordered_set.h"
#include "../evaluators/g_evaluator.h"
#include "../evaluators/pref_evaluator.h"

#include "../plugins/plugin.h"
#include "../task_utils/successor_generator.h"
#include "../utils/logging.h"
#include "../utils/system.h"
#include "../task_utils/task_properties.h"

#include <queue>

using namespace std;
using utils::ExitCode;

namespace enforced_hill_climbing_search {
using GEval = g_evaluator::GEvaluator;
using PrefEval = pref_evaluator::PrefEvaluator;

EnforcedHillClimbingSearch::EnforcedHillClimbingSearch(
    const shared_ptr<Evaluator> &h,
    OperatorCost cost_type, int bound, double max_time,
    const string &description, utils::Verbosity verbosity)
    : SearchAlgorithm(
          cost_type, bound, max_time, description, verbosity),
      evaluator(h) {}

void EnforcedHillClimbingSearch::initialize() {
    assert(evaluator);
    log << "Conducting enforced hill-climbing search." << endl;

    State initial_state = state_registry.get_initial_state();
    EvaluationContext current_eval_context(initial_state, &statistics);
    bool dead_end = current_eval_context.is_evaluator_value_infinite(evaluator.get());
    statistics.inc_evaluated_states();
    print_initial_evaluator_values(current_eval_context);

    if (dead_end) {
        log << "Initial state is a dead end, no solution" << endl;
        if (evaluator->dead_ends_are_reliable())
            utils::exit_with(ExitCode::SEARCH_UNSOLVABLE);
        else
            utils::exit_with(ExitCode::SEARCH_UNSOLVED_INCOMPLETE);
    }
    
    plan_so_far.push_back(std::make_pair(OperatorID::no_operator, initial_state.get_id()));
    current_best_h = current_eval_context.get_evaluator_value(evaluator.get());
}

void EnforcedHillClimbingSearch::extend_plan_so_far(State &improver, int depth, SearchSpace &ehc_space) {

    vector<OperatorID> plan_extension;
    ehc_space.trace_path(improver, plan_extension, depth+1);
    State start = state_registry.lookup_state(plan_so_far.back().second);
    for (auto op_id : plan_extension) {
        SearchNode start_node = ehc_space.get_node(start);
        OperatorProxy op = task_proxy.get_operators()[op_id];
        State next = state_registry.get_successor_state(start, op);
        SearchNode next_node = ehc_space.get_node(next);
        next_node.open_new_node(start_node, op, get_adjusted_cost(op));
        plan_so_far.push_back(make_pair(op_id, next.get_id()));
        start = next;
    }   

}

SearchStatus EnforcedHillClimbingSearch::step() {

    StateRegistry ehc_registry(task_proxy);
    SearchSpace ehc_space(ehc_registry, log);

    int depth = 0;
    queue<StateID> brfs;
    if (plan_so_far.back().first == OperatorID::no_operator) { // special case for initial state
        State initial_state = ehc_registry.get_initial_state();
        SearchNode node = ehc_space.get_node(initial_state);
        node.open_initial();
        brfs.push(initial_state.get_id());
    } else { 
        // here get_successor_state() generates the last improver in the local ehc_registry,
        //    using the last state in plan_so_far from the global state_registry as the parent
        State p_s = state_registry.lookup_state( (plan_so_far.end()-2)->second );
        OperatorProxy op = task_proxy.get_operators()[(plan_so_far.end()-1)->first];
        State s = ehc_registry.get_successor_state(
            p_s,
            op
        );
        SearchNode node = ehc_space.get_node(s);
        SearchNode p_node = search_space.get_node(p_s);
        node.open_new_node(p_node, op, get_adjusted_cost(op));
        brfs.push(s.get_id());
    }

    while ( !brfs.empty() ) {
        int level_size = brfs.size();
        while (level_size--) {
            StateID s_id = brfs.front();
            brfs.pop();
            State s = ehc_registry.lookup_state(s_id);
            SearchNode s_node = ehc_space.get_node(s);
            s_node.close();
            statistics.inc_expanded();

            vector<OperatorID> successor_operators;
            successor_generator.generate_applicable_ops(s, successor_operators);
            for (OperatorID op_id : successor_operators) {
                
                OperatorProxy op = task_proxy.get_operators()[op_id];
                State state = ehc_registry.get_successor_state(s, op);
                statistics.inc_generated();

                SearchNode node = ehc_space.get_node(state);
                if (node.is_open() || node.is_dead_end() || node.is_closed()) {
                    continue;
                }

                if (node.is_new()) {
                    node.open_new_node(s_node, op,
                                    get_adjusted_cost(op));
                }

                int g = s_node.get_g() + get_adjusted_cost(op);
                EvaluationContext eval_context(state, g, false, &statistics); 
                statistics.inc_evaluated_states();
                
                // deadends
                if (eval_context.is_evaluator_value_infinite(evaluator.get())) {
                    node.mark_as_dead_end();
                    statistics.inc_dead_ends();
                    continue;
                }
                
                // goals
                if (task_properties::is_goal_state(task_proxy, state)) {

                    extend_plan_so_far(state, depth, ehc_space);
                    vector<OperatorID> plan;
                    for (unsigned i=1; i<plan_so_far.size(); i++) {
                        plan.push_back(plan_so_far[i].first);
                    }
                    set_plan(plan);
                    return SOLVED;
                }
                
                // new best heuristic value
                int h = eval_context.get_evaluator_value(evaluator.get());
                if (h < current_best_h) {

                    extend_plan_so_far(state, depth, ehc_space);
                    current_best_h = h;
                    search_progress.check_progress(eval_context);
                    return IN_PROGRESS;
                }
                brfs.push(state.get_id());

            }
        }
        depth+=1;        
    }
    log << "No solution - FAILED" << endl;
    return FAILED;
}

void EnforcedHillClimbingSearch::print_statistics() const {
    statistics.print_detailed_statistics();
}

class EnforcedHillClimbingSearchFeature
    : public plugins::TypedFeature<SearchAlgorithm, EnforcedHillClimbingSearch> {
public:
    EnforcedHillClimbingSearchFeature() : TypedFeature("ehc") {
        document_title("Enforced hill-climbing");
        document_synopsis("");

        add_option<shared_ptr<Evaluator>>("h", "heuristic");
        add_search_algorithm_options_to_feature(*this, "ehc");
    }

    virtual shared_ptr<EnforcedHillClimbingSearch>
    create_component(const plugins::Options &opts) const override {
        return plugins::make_shared_from_arg_tuples<EnforcedHillClimbingSearch>(
            opts.get<shared_ptr<Evaluator>>("h"),
            get_search_algorithm_arguments_from_options(opts)
        );
    }
};

static plugins::FeaturePlugin<EnforcedHillClimbingSearchFeature> _plugin;
}