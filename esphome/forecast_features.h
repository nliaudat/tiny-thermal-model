// Builds the 30 inputs of the forecast models on the device, in the order of
// model/output/forecast_report.json. Plain C++, so that it can be tested on a PC.
#pragma once
#include <cmath>
#include <initializer_list>

namespace thermal {

class History {
 public:
  static const int STEPS = 193;  // 48 hours of 15 minute averages, plus the present one

  // Call about once a minute. A missing value (NaN) is ignored.
  void add(float room, float target, float outdoor, float solar) {
    const float values[4] = {room, target, outdoor, solar};
    for (int i = 0; i < 4; i++) {
      now_[i] = values[i];
      if (!std::isnan(values[i])) {
        sum_[i] += values[i];
        count_[i]++;
      }
    }
  }

  // Call every 15 minutes: stores the average of the readings since the last call.
  void close_step() {
    head_ = (head_ + 1) % STEPS;
    for (int i = 0; i < 4; i++) {
      data_[head_][i] = count_[i] ? sum_[i] / count_[i] : NAN;
      sum_[i] = 0;
      count_[i] = 0;
    }
    if (filled_ < STEPS)
      filled_++;
  }

  int hours_filled() const { return (filled_ - 1) / 4; }
  float room_now() const { return now_[0]; }

  // False until 48 hours are recorded, or while too much of them is missing.
  // hour is the local time of day (13.5 = 13:30), day_of_year starts at 1.
  bool features(float hour, int day_of_year, float *out) const {
    const float room = now_[0], target = now_[1], outdoor = now_[2], solar = now_[3];
    if (filled_ < STEPS || std::isnan(room) || std::isnan(target) || std::isnan(outdoor) || std::isnan(solar))
      return false;
    int n = 0;
    out[n++] = room - 21;
    out[n++] = outdoor - room;
    out[n++] = solar / 500;
    out[n++] = target - room;
    for (int hours : {1, 3, 6, 12, 24, 48})
      out[n++] = ago(hours * 4, 0) - room;
    const int windows[4][2] = {{0, 3}, {3, 12}, {12, 24}, {24, 48}};
    for (const auto &w : windows) {
      out[n++] = mean(w[0] * 4, w[1] * 4, 0) - room;
      out[n++] = mean(w[0] * 4, w[1] * 4, 1) - room;
      out[n++] = mean(w[0] * 4, w[1] * 4, 2) - room;
      out[n++] = mean(w[0] * 4, w[1] * 4, 3) / 500;
    }
    const float two_pi = 6.2831853f;
    out[n++] = sinf(two_pi * hour / 24);
    out[n++] = cosf(two_pi * hour / 24);
    out[n++] = sinf(two_pi * day_of_year / 365);
    out[n++] = cosf(two_pi * day_of_year / 365);
    for (int i = 0; i < n; i++)
      if (std::isnan(out[i]))
        return false;
    return true;
  }

 private:
  // Average stored `steps` steps ago.
  float ago(int steps, int signal) const { return data_[(head_ - steps + STEPS) % STEPS][signal]; }

  // Average over the steps [near, far) ago; NaN if less than 80 % of them are known.
  float mean(int near, int far, int signal) const {
    float sum = 0;
    int count = 0;
    for (int i = near; i < far; i++) {
      const float value = ago(i, signal);
      if (!std::isnan(value)) {
        sum += value;
        count++;
      }
    }
    return count * 5 >= (far - near) * 4 ? sum / count : NAN;
  }

  float data_[STEPS][4] = {};
  float now_[4] = {NAN, NAN, NAN, NAN};
  float sum_[4] = {};
  int count_[4] = {};
  int head_ = 0;
  int filled_ = 0;
};

}  // namespace thermal
