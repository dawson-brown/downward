#ifndef PER_LOCAL_STATE_INFORMATION_H
#define PER_LOCAL_STATE_INFORMATION_H

#include "state_registry.h"

#include "algorithms/subscriber.h"
#include "utils/collections.h"
#include "utils/hash.h"

#include <cassert>
#include <iostream>
#include <unordered_map>

/*
  PerLocalStateInformation is used to associate information with a subset of states in a registry.
  PerLocalStateInformation<Entry> is implemented as an unordered map
  from states to objects of class Entry. However, lookup of unknown states is
  supported and leads to insertion of a default value (similar to the
  defaultdict class in Python).

  It is common in many use cases that we look up information for states from
  the same registry in sequence. Therefore, to make step 1. more efficient, we
  remember (in "cached_registry" and "cached_entries") the results of the
  previous lookup and reuse it on consecutive lookups for the same registry.

  A PerLocalStateInformation object subscribes to every StateRegistry for which it
  stores information. Once a StateRegistry is destroyed, it notifies all
  subscribed objects, which in turn destroy all information stored for states
  in that registry.
*/
template<class Entry>
class PerLocalStateInformation : public subscriber::Subscriber<StateRegistry> {
    const Entry default_value;
    std::unordered_map<const StateRegistry *, utils::HashMap<int, Entry> * > entries_by_registry;

    mutable const StateRegistry *cached_registry;
    mutable utils::HashMap<int, Entry> *cached_entries;

    /*
      Returns the HashMap associated with the given StateRegistry.
      If no map is associated with this registry yet, an empty one is created.
      Both the registry and the returned map are cached to speed up
      consecutive calls with the same registry.
    */
    utils::HashMap<int, Entry> *get_entries(const StateRegistry *registry) {
        if (cached_registry != registry) {
            cached_registry = registry;
            auto it = entries_by_registry.find(registry);
            if (it == entries_by_registry.end()) {
                cached_entries = new utils::HashMap<int, Entry>();
                entries_by_registry[registry] = cached_entries;
                registry->subscribe(this);
            } else {
                cached_entries = it->second;
            }
        }
        assert(cached_registry == registry && cached_entries == entries_by_registry[registry]);
        return cached_entries;
    }

    /*
      Returns the HashMap associated with the given StateRegistry.
      Returns nullptr, if no map is associated with this registry yet.
      Otherwise, both the registry and the returned map are cached to speed
      up consecutive calls with the same registry.
    */
    const utils::HashMap<int, Entry> *get_entries(const StateRegistry *registry) const {
        if (cached_registry != registry) {
            const auto it = entries_by_registry.find(registry);
            if (it == entries_by_registry.end()) {
                return nullptr;
            } else {
                cached_registry = registry;
                cached_entries = const_cast<utils::HashMap<int, Entry> *>(it->second);
            }
        }
        assert(cached_registry == registry);
        return cached_entries;
    }

public:
    PerLocalStateInformation()
        : default_value(),
          cached_registry(nullptr),
          cached_entries(nullptr) {
    }

    explicit PerLocalStateInformation(const Entry &default_value_)
        : default_value(default_value_),
          cached_registry(nullptr),
          cached_entries(nullptr) {
    }

    PerLocalStateInformation(const PerLocalStateInformation<Entry> &) = delete;
    PerLocalStateInformation &operator=(const PerLocalStateInformation<Entry> &) = delete;

    virtual ~PerLocalStateInformation() override {
        for (auto it : entries_by_registry) {
            delete it.second;
        }
    }

    const utils::HashMap<int, Entry> * get_registry_entries(const StateRegistry *registry) {
        const auto it = entries_by_registry.find(registry);
        if (it == entries_by_registry.end()) {
            return nullptr;
        }
        return const_cast<utils::HashMap<int, Entry> *>(it->second);
    }

    void remove_entry(const State &state) {
        const StateRegistry *registry = state.get_registry();
        if (!registry) {
            std::cerr << "Tried to access per-state information with an "
                      << "unregistered state." << std::endl;
            utils::exit_with(utils::ExitCode::SEARCH_CRITICAL_ERROR);
        }
        utils::HashMap<int, Entry> *entries = get_entries(registry);
        assert(state.get_id() != StateID::no_state);
        int state_id = state.get_id().value;
        assert(utils::in_bounds(state_id, *registry));
        if (entries->find(state_id) != entries->end()) {
            entries->erase(state_id);
        }
    }

    Entry &operator[](const State &state) {
        const StateRegistry *registry = state.get_registry();
        if (!registry) {
            std::cerr << "Tried to access per-state information with an "
                      << "unregistered state." << std::endl;
            utils::exit_with(utils::ExitCode::SEARCH_CRITICAL_ERROR);
        }
        utils::HashMap<int, Entry> *entries = get_entries(registry);
        assert(state.get_id() != StateID::no_state);
        int state_id = state.get_id().value;
        assert(utils::in_bounds(state_id, *registry));
        if (entries->find(state_id) == entries->end()) {
            entries->emplace(state_id, default_value);
        }
        return (*entries)[state_id];
    }

    const Entry &operator[](const State &state) const {
        const StateRegistry *registry = state.get_registry();
        if (!registry) {
            std::cerr << "Tried to access per-state information with an "
                      << "unregistered state." << std::endl;
            utils::exit_with(utils::ExitCode::SEARCH_CRITICAL_ERROR);
        }
        const utils::HashMap<int, Entry> *entries = get_entries(registry);
        if (!entries) {
            return default_value;
        }
        assert(state.get_id() != StateID::no_state);
        int state_id = state.get_id().value;
        assert(utils::in_bounds(state_id, *registry));
        if (entries->find(state_id) == entries->end()) {
            return default_value;
        }
        return (*entries)[state_id];
    }

    virtual void notify_service_destroyed(const StateRegistry *registry) override {
        delete entries_by_registry[registry];
        entries_by_registry.erase(registry);
        if (registry == cached_registry) {
            cached_registry = nullptr;
            cached_entries = nullptr;
        }
    }
};

#endif
