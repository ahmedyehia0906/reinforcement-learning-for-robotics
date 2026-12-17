// SPDX-License-Identifier: Apache-2.0
// Screen-down IMU calibration (wheels up) inside the dashboard firmware. The maths and limits are in cal_math.h:
// 1 s settling, 5 s of raw samples, offset = (mean - expected) * 65536 with gravity expected at az = -1 g,
// 2 s check of the corrected readings. New values are held in RAM until the page sends "C save".
// Gyro z is only reported, not required (balancing does not use it).
// Output lines:  K,state,<idle|settle|capture|check|review>,progress
//                K,result,problems,n,<mean x6>,<std x6>,<old x6>,<new x6>
//                K,check,ok,<corrected mean x6>        K,msg,<info|saved|error>,text
#pragma once
#include <M5Unified.h>
#include <Preferences.h>

#include "cal_math.h"

namespace calrun {

enum State { IDLE, SETTLE, CAPTURE, CHECK, REVIEW };
const char* const NAMES[] = {"idle", "settle", "capture", "check", "review"};
const unsigned long SETTLE_MS = 1000, CAPTURE_MS = 5000, CHECK_MS = 2000;

State state = IDLE;
unsigned long state_start = 0, last_report = 0;
cal::Accum acc;
int32_t old_offset[6];
double check_sum[6];
uint32_t check_n = 0;

inline bool busy() { return state == SETTLE || state == CAPTURE || state == CHECK; }
inline void msg(const char* level, const char* text) { Serial.printf("K,msg,%s,%s\n", level, text); }
inline void read_offsets(int32_t out[6]) { for (int i = 0; i < 6; i++) out[i] = M5.Imu.getOffsetData(i); }
inline void apply_offsets(const int32_t in[6]) { for (int i = 0; i < 6; i++) M5.Imu.setOffsetData(i, in[i]); }

inline void report() {
  unsigned long span = state == SETTLE ? SETTLE_MS : state == CAPTURE ? CAPTURE_MS : state == CHECK ? CHECK_MS : 0;
  float progress = span ? min(1.0f, (millis() - state_start) / (float)span) : 0.0f;
  Serial.printf("K,state,%s,%.2f\n", NAMES[state], progress);
  last_report = millis();
}
inline void go(State s) { state = s; state_start = millis(); report(); }

inline void discard() {
  if (state == IDLE) return;
  apply_offsets(old_offset);
  msg("info", "New values discarded. The stored calibration is unchanged.");
  go(IDLE);
}

inline void start() {
  if (busy()) return;
  if (M5.Imu.getType() != m5::imu_mpu6886) { msg("error", "Unexpected IMU type: only the MPU6886 is supported."); return; }
  if (state == REVIEW) apply_offsets(old_offset);
  read_offsets(old_offset);
  go(SETTLE);
}

// Write the offsets now in RAM to flash and read them back
inline bool store() {
  int32_t wanted[6], back[6];
  read_offsets(wanted);
  if (!M5.Imu.saveOffsetToNVS()) return false;
  M5.Imu.clearOffsetData();
  if (!M5.Imu.loadOffsetFromNVS()) return false;
  read_offsets(back);
  return memcmp(wanted, back, sizeof(back)) == 0;
}

// Returns true when the stored calibration changed
inline bool save() {
  if (state != REVIEW) { msg("error", "Nothing to save. Run a calibration first."); return false; }
  Preferences prefs;
  prefs.begin("balacal", false);
  // "bk" is the calibration found before the very first save (never overwritten), "prev" the one before this save
  bool backed_up = (prefs.isKey("bk") || prefs.putBytes("bk", old_offset, sizeof(old_offset)) == sizeof(old_offset))
                   && prefs.putBytes("prev", old_offset, sizeof(old_offset)) == sizeof(old_offset);
  prefs.end();
  if (!backed_up) { msg("error", "Could not back up the old calibration: nothing was saved."); return false; }
  bool ok = store();
  msg(ok ? "saved" : "error", ok ? "Calibration saved on the robot and read back." : "Saving failed: the values read back differ.");
  go(IDLE);
  return ok;
}

inline bool restore_previous() {
  if (busy()) return false;
  int32_t prev[6];
  Preferences prefs;
  prefs.begin("balacal", true);
  size_t n = prefs.getBytes("prev", prev, sizeof(prev));
  prefs.end();
  if (n != sizeof(prev)) { msg("error", "No previous calibration stored yet."); return false; }
  apply_offsets(prev);
  bool ok = store();
  msg(ok ? "saved" : "error", ok ? "Previous calibration restored." : "Restore failed.");
  go(IDLE);
  return ok;
}

inline void print6(const float v[6]) { for (int i = 0; i < 6; i++) Serial.printf(",%.4f", v[i]); }
inline void print6(const int32_t v[6]) { for (int i = 0; i < 6; i++) Serial.printf(",%ld", (long)v[i]); }

// Call once per loop; fresh is the return value of M5.Imu.update()
inline void step(bool fresh) {
  if (state == IDLE || state == REVIEW) return;
  if (fresh && state == CAPTURE) {
    int16_t raw[6];
    for (int i = 0; i < 6; i++) raw[i] = M5.Imu.getRawData(i);
    acc.add(raw);
  }
  if (fresh && state == CHECK) {
    auto d = M5.Imu.getImuData();
    float c[6] = {d.accel.x, d.accel.y, d.accel.z, d.gyro.x, d.gyro.y, d.gyro.z};
    for (int i = 0; i < 6; i++) check_sum[i] += c[i];
    check_n++;
  }
  unsigned long elapsed = millis() - state_start;
  if (state == SETTLE && elapsed >= SETTLE_MS) {
    acc = cal::Accum();
    go(CAPTURE);
  } else if (state == CAPTURE && elapsed >= CAPTURE_MS) {
    cal::Result r = cal::evaluate(acc);
    Serial.printf("K,result,%u,%lu", r.problems, (unsigned long)r.n);
    print6(r.mean); print6(r.stddev); print6(old_offset); print6(r.offset);
    Serial.println();
    if (r.problems) { go(IDLE); return; }
    apply_offsets(r.offset);          // RAM only
    for (int i = 0; i < 6; i++) check_sum[i] = 0;
    check_n = 0;
    go(CHECK);
  } else if (state == CHECK && elapsed >= CHECK_MS) {
    float v[6];
    for (int i = 0; i < 6; i++) v[i] = check_n ? (float)(check_sum[i] / check_n) : 99.0f;
    const float gyr_xy_only[3] = {v[3], v[4], 0.0f};
    bool ok = check_n > 200 && cal::verified(v, gyr_xy_only);
    Serial.printf("K,check,%d", ok ? 1 : 0);
    print6(v);
    Serial.println();
    if (ok) go(REVIEW);
    else { apply_offsets(old_offset); go(IDLE); }
  } else if (millis() - last_report >= 200) {
    report();
  }
}

}  // namespace calrun
