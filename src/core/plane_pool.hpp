#ifndef LUMICE_CORE_PLANE_POOL_HPP_
#define LUMICE_CORE_PLANE_POOL_HPP_

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

namespace lumice {

// The float planes a drain reads the device picture into, kept for the next drain. A plane goes from
// the simulator to the consumer and, when it becomes a picture itself, on to whoever shows that; the
// last one to need it gives it back, on its own thread. A fresh plane would be cleared and paged in
// only to be overwritten whole, which at 2048x1024 takes longer than the readback.
class PlanePool {
 public:
  // `size` floats of arbitrary content.
  std::vector<float> Take(size_t size) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = std::find_if(free_.begin(), free_.end(), [size](const auto& p) { return p.size() == size; });
      if (it != free_.end()) {
        std::vector<float> plane = std::move(*it);
        free_.erase(it);
        return plane;
      }
    }
    return std::vector<float>(size);
  }

  void Give(std::vector<float>&& plane) {
    if (plane.empty()) {
      return;
    }
    std::vector<float> evicted;  // outlives the lock, so its memory is released without it
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_.size() >= kMaxFree) {
      evicted = std::move(free_.front());  // the longest unused, so sizes no longer asked for leave
      free_.erase(free_.begin());
    }
    free_.push_back(std::move(plane));
  }

  size_t FreeCountForTest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_.size();
  }

 private:
  // One on screen, one being filled and one being added up are in use at a time.
  static constexpr size_t kMaxFree = 3;

  mutable std::mutex mutex_;
  std::vector<std::vector<float>> free_;
};

}  // namespace lumice

#endif  // LUMICE_CORE_PLANE_POOL_HPP_
