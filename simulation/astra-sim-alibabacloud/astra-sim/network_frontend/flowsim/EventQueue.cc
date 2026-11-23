#include "EventQueue.h"
#include <stdexcept>

EventId EventQueue::schedule_event(EventTime time, Callback callback, CallbackArg arg) {
  if (time < now_ || !callback) throw std::invalid_argument("Invalid flowSim event time or callback");
  const auto id = next_id_++;
  heap_.push(Entry{time, id, callback, arg});
  return id;
}

void EventQueue::cancel_event(EventId id) noexcept {
  if (id == 0) return;
  prune();
  if (heap_.empty()) return;
  if (heap_.top().id == id) {
    heap_.pop();
    return;
  }
  cancelled_.insert(id);
  if (cancelled_.size() > 4096 && cancelled_.size() > heap_.size()) {
    std::vector<Entry> kept;
    kept.reserve(heap_.size());
    while (!heap_.empty()) {
      const Entry top = heap_.top();
      heap_.pop();
      if (!cancelled_.count(top.id)) kept.push_back(top);
    }
    cancelled_.clear();
    heap_ = std::priority_queue<Entry, std::vector<Entry>, Greater>(Greater{}, std::move(kept));
  }
}

void EventQueue::proceed() {
  prune();
  if (heap_.empty()) throw std::logic_error("Cannot advance an empty event queue");
  const Entry item = heap_.top();
  heap_.pop();
  now_ = item.time;
  item.callback(item.arg);
}

bool EventQueue::take_current(Callback callback, CallbackArg& arg) noexcept {
  prune();
  if (heap_.empty()) return false;
  const Entry& top = heap_.top();
  if (top.time != now_ || top.callback != callback) return false;
  arg = top.arg;
  heap_.pop();
  return true;
}

void EventQueue::advance_clock(EventTime time) {
  prune();
  if (time < now_ || (!heap_.empty() && heap_.top().time <= time)) {
    throw std::logic_error("Unprocessed event before requested flowSim time");
  }
  now_ = time;
}
