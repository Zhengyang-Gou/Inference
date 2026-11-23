// Adapted from liecn/SimAI flowSim, commit 446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042.
// Modified: deterministic event ordering, safe cancellation and online advancement.
#ifndef SIMAI_FLOWSIM_EVENT_QUEUE_H
#define SIMAI_FLOWSIM_EVENT_QUEUE_H
#include <map>
#include <limits>
#include "Type.h"
class EventQueue {
 public:
  EventTime get_current_time() const noexcept { return now_; }
  bool finished() const noexcept { return events_.empty(); }
  EventTime next_event_time() const noexcept { return events_.empty() ? std::numeric_limits<EventTime>::max() : events_.begin()->first.first; }
  void proceed();
  // Extract the next event only if it matches the current time and callback.
  bool take_current(Callback callback, CallbackArg& arg) noexcept;
  void advance_clock(EventTime time);
  void clear_all_events() noexcept { events_.clear(); ids_.clear(); }
  EventId schedule_event(EventTime time, Callback callback, CallbackArg arg);
  void cancel_event(EventId id) noexcept;
 private:
  using Key=std::pair<EventTime,EventId>;
  EventTime now_=0;
  EventId next_id_=1;
  std::map<Key,std::pair<Callback,CallbackArg>> events_;
  std::map<EventId,Key> ids_;
};
#endif
