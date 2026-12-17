// Single-pose IMU calibration (robot lying screen down). Plain C++ so it can be tested on the PC.
// Axis order everywhere: ax ay az gx gy gz, in raw sensor counts (MPU6886 at +-8 g and +-2000 deg/s).
//
// M5Unified applies   value = resolution * (raw * 65536 - offset) / 65536
// so an offset is the raw error multiplied by 65536. Screen down, gravity should read az = -1 g
// and every other axis 0.
#pragma once
#include <math.h>
#include <stdint.h>

namespace cal {

const float ACC_LSB_PER_G = 32768.0f / 8.0f;        // 4096
const float GYR_LSB_PER_DPS = 32768.0f / 2000.0f;   // 16.384
const float EXPECTED_G[3] = {0.0f, 0.0f, -1.0f};    // screen down

const uint32_t MIN_SAMPLES = 700;       // 5 s at 200 Hz is about 1000
const float MAX_GYR_STD_DPS = 1.0f;     // more than this: the robot moved
const float MAX_ACC_STD_G = 0.02f;
const float MAX_PEAK_DPS = 5.0f;        // a single bump larger than this spoils the average
const float MIN_DOWN_G = 0.80f;         // az must be below -0.80 g
const float MAX_TILT_G = 0.15f;         // |ax|, |ay| (about 8.6 degrees)
const float MAX_Z_ERROR_G = 0.15f;
const float MAX_GYR_BIAS_DPS = 30.0f;

enum Problem : uint16_t {
  TOO_FEW = 1, MOVED_GYRO = 2, MOVED_ACC = 4, BUMPED = 8,
  NOT_SCREEN_DOWN = 16, TILTED = 32, Z_ERROR = 64, GYRO_BIAS = 128
};

struct Accum {
  double sum[6] = {0}, sumsq[6] = {0};
  int16_t lo[6] = {0}, hi[6] = {0};
  uint32_t n = 0;
  void add(const int16_t raw[6]) {
    for (int i = 0; i < 6; i++) {
      sum[i] += raw[i];
      sumsq[i] += (double)raw[i] * raw[i];
      if (n == 0 || raw[i] < lo[i]) lo[i] = raw[i];
      if (n == 0 || raw[i] > hi[i]) hi[i] = raw[i];
    }
    n++;
  }
};

struct Result {
  uint16_t problems = 0;
  uint32_t n = 0;
  float mean[6] = {0};       // raw counts
  float stddev[6] = {0};     // raw counts
  int32_t offset[6] = {0};   // M5Unified units; only meaningful when problems == 0
};

inline Result evaluate(const Accum& a) {
  Result r;
  r.n = a.n;
  if (a.n < MIN_SAMPLES) r.problems |= TOO_FEW;
  if (a.n == 0) return r;
  for (int i = 0; i < 6; i++) {
    double m = a.sum[i] / a.n;
    double v = a.sumsq[i] / a.n - m * m;
    r.mean[i] = (float)m;
    r.stddev[i] = (float)sqrt(v > 0 ? v : 0);
  }
  for (int i = 0; i < 3; i++) {
    if (r.stddev[i] > MAX_ACC_STD_G * ACC_LSB_PER_G) r.problems |= MOVED_ACC;
    int g = i + 3;
    if (r.stddev[g] > MAX_GYR_STD_DPS * GYR_LSB_PER_DPS) r.problems |= MOVED_GYRO;
    float peak = fmaxf((float)a.hi[g] - r.mean[g], r.mean[g] - (float)a.lo[g]);
    if (peak > MAX_PEAK_DPS * GYR_LSB_PER_DPS) r.problems |= BUMPED;
    if (fabsf(r.mean[g]) > MAX_GYR_BIAS_DPS * GYR_LSB_PER_DPS) r.problems |= GYRO_BIAS;
  }
  if (r.mean[2] > -MIN_DOWN_G * ACC_LSB_PER_G) {
    r.problems |= NOT_SCREEN_DOWN;
  } else if (fabsf(r.mean[2] - EXPECTED_G[2] * ACC_LSB_PER_G) > MAX_Z_ERROR_G * ACC_LSB_PER_G) {
    r.problems |= Z_ERROR;
  }
  if (fabsf(r.mean[0]) > MAX_TILT_G * ACC_LSB_PER_G || fabsf(r.mean[1]) > MAX_TILT_G * ACC_LSB_PER_G) r.problems |= TILTED;
  if (r.problems == 0) {
    for (int i = 0; i < 6; i++) {
      double expected = i < 3 ? EXPECTED_G[i] * ACC_LSB_PER_G : 0.0;
      r.offset[i] = (int32_t)llround(((double)r.mean[i] - expected) * 65536.0);
    }
  }
  return r;
}

// Check of the CORRECTED readings (g and deg/s) after the new offsets are applied
const float VERIFY_ACC_G = 0.01f;
const float VERIFY_GYR_DPS = 0.5f;
inline bool verified(const float acc_g[3], const float gyr_dps[3]) {
  for (int i = 0; i < 3; i++) {
    if (fabsf(acc_g[i] - EXPECTED_G[i]) > VERIFY_ACC_G) return false;
    if (fabsf(gyr_dps[i]) > VERIFY_GYR_DPS) return false;
  }
  return true;
}

}  // namespace cal
