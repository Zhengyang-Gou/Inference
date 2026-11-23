// Adapted from liecn/SimAI flowSim, commit 446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042.
// Modified: deterministic event ordering, safe cancellation and online advancement.
#ifndef SIMAI_FLOWSIM_EVENT_QUEUE_H
#define SIMAI_FLOWSIM_EVENT_QUEUE_H
#include <limits>
#include <queue>
#include <unordered_set>
#include <vector>
#include "Type.h"

class EventQueue {
 public:
  EventTime get_current_time() const noexcept { return now_; }
  bool finished() const noexcept {
    prune();
    return heap_.empty();
  }
  EventTime next_event_time() const noexcept {
    prune();
    return heap_.empty() ? std::numeric_limits<EventTime>::max() : heap_.top().time;
  }
  void proceed();
  // Extract the next event only if it matches the current time and callback.
  bool take_current(Callback callback, CallbackArg& arg) noexcept;
  void advance_clock(EventTime time);
  void clear_all_events() noexcept {
    heap_ = {};
    cancelled_.clear();
  }
  EventId schedule_event(EventTime time, Callback callback, CallbackArg arg);
  void cancel_event(EventId id) noexcept;

 private:
  struct Entry {
    EventTime time;
    EventId id;
    Callback callback;
    CallbackArg arg;
  };
  struct Greater {
    bool operator()(const Entry& a, const Entry& b) const noexcept {
      return a.time > b.time || (a.time == b.time && a.id > b.id);
    }
  };

  void prune() const noexcept {
    while (!heap_.empty() && !cancelled_.empty()) {
      auto it = cancelled_.find(heap_.top().id);
      if (it == cancelled_.end()) break;
      cancelled_.erase(it);
      heap_.pop();
    }
  }

  EventTime now_ = 0;
  EventId next_id_ = 1;
  mutable std::priority_queue<Entry, std::vector<Entry>, Greater> heap_;
  mutable std::unordered_set<EventId> cancelled_;
};
#endif
