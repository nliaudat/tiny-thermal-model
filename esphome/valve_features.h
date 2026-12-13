// Builds inputs 30 to 35 of the forecast with valves (model/output/forecast_valves.tflite).
// Inputs 0 to 29 come from forecast_features.h. Plain C++, so that it can be tested on a PC.
#pragma once
#include <cmath>

namespace thermal {

class ValveHistory {
 public:
  static const int STEPS = 193;  // as History in forecast_features.h

  // Call about once a minute with the present opening of the room's valve, 0 to 1
  // (not percent). Call it together with History::add.
  void add(float opening) {
    now_ = opening;
    if (!std::isnan(opening)) {
      sum_ += opening;
      count_++;
    }
  }

  // Call every 15 minutes, together with History::close_step.
  void close_step() {
    head_ = (head_ + 1) % STEPS;
    data_[head_] = count_ ? sum_ / count_ : NAN;
    sum_ = 0;
    count_ = 0;
    if (filled_ < STEPS)
      filled_++;
  }

  // Writes 6 values. False until 48 hours of openings are recorded: then make no
  // prediction. The model is poor without them.
  bool features(float *out) const {
    if (filled_ < STEPS || std::isnan(now_))
      return false;
    const int windows[4][2] = {{0, 3}, {3, 12}, {12, 24}, {24, 48}};
    int n = 0;
    out[n++] = now_;
    for (const auto &w : windows) {
      const float value = mean(w[0] * 4, w[1] * 4);
      if (std::isnan(value))
        return false;
      out[n++] = value;
    }
    out[n++] = 1;  // valve_known
    return true;
  }

 private:
  float mean(int near, int far) const {
    float sum = 0;
    int count = 0;
    for (int i = near; i < far; i++) {
      const float value = data_[(head_ - i + STEPS) % STEPS];
      if (!std::isnan(value)) {
        sum += value;
        count++;
      }
    }
    return count * 5 >= (far - near) * 4 ? sum / count : NAN;
  }

  float data_[STEPS] = {};
  float now_ = NAN;
  float sum_ = 0;
  int count_ = 0;
  int head_ = 0;
  int filled_ = 0;
};

}  // namespace thermal
