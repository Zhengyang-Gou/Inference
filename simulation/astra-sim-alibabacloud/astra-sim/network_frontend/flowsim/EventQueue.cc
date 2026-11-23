#include "EventQueue.h"
#include <stdexcept>
EventId EventQueue::schedule_event(EventTime time, Callback callback, CallbackArg arg) {
  if(time<now_ || !callback) throw std::invalid_argument("Invalid flowSim event time or callback");
  const auto id=next_id_++;
  const Key key{time, id};
  const auto event = events_.emplace(key, std::make_pair(callback, arg)).first;
  try {
    ids_.emplace(id, key);
  } catch (...) {
    events_.erase(event);
    throw;
  }
  return id;
}
void EventQueue::cancel_event(EventId id) noexcept {
  auto it=ids_.find(id); if(it==ids_.end()) return; events_.erase(it->second); ids_.erase(it);
}
void EventQueue::proceed() {
  if(events_.empty()) throw std::logic_error("Cannot advance an empty event queue");
  const auto item=*events_.begin(); events_.erase(events_.begin()); ids_.erase(item.first.second);
  now_=item.first.first; item.second.first(item.second.second);
}
bool EventQueue::take_current(Callback callback, CallbackArg& arg) noexcept {
  const auto next = events_.begin();
  if (next == events_.end() || next->first.first != now_ ||
      next->second.first != callback) return false;
  arg = next->second.second;
  ids_.erase(next->first.second);
  events_.erase(next);
  return true;
}
void EventQueue::advance_clock(EventTime time) {
  if(time<now_ || (!events_.empty() && events_.begin()->first.first<=time)) throw std::logic_error("Unprocessed event before requested flowSim time");
  now_=time;
}
