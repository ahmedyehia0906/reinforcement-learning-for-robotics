// SPDX-License-Identifier: Apache-2.0
// Builds on Shawn Hymel's reinforcement-learning-for-robotics (bala.cpp/bala.h and the control loop are his).
// Balance bot with several policies, live tuning and telemetry over serial.
// Based on balance_bot_fixes.ino (Shawn Hymel / chapter 04). Same control loop, 200 Hz, same observation order.
//
// Safety:
//  - Motors are OFF at boot and after every reset. They only run after the host sends "M 1".
//  - The host must send a heartbeat ("H") at least every HEARTBEAT_TIMEOUT_MS while motors are on, else motors go off.
//  - Motor commands are clamped to +-1023. The motors also stop at the tip threshold, as before.
//
// Serial protocol, 921600 baud, one line each, '\n' terminated.
//   host -> robot:  M 0|1   motors off/on      Y n   select policy      S name value   set a parameter
//                   C start|save|discard|restore   screen-down IMU calibration (motors off), see calibration.h
//                   D       reset parameters   H     heartbeat          ?              report everything
//   robot -> host:  T,ms,policy,motors,state,pitch,rate,velL,velR,actL,actR,loop_us,drops,rawVelL,rawVelR,rawActL,rawActR   (100 Hz)
//                   velL/velR: wheel velocity the policy sees (vel_n steps); rawVel: one-step encoder difference;
//                   actL/actR: after the action filter and deadband; rawAct: policy output
//                   P,name=value,...   parameters      I,...  info      E,text   event      B,mV,level   battery
//   state: 0 motors off, 1 running, 2 tipped, 3 restarting
#include <math.h>
#include <M5Unified.h>

#include "actor_0.h"
#include "actor_1.h"
#include "actor_2.h"
#include "actor_3.h"
#include "actor_4.h"
#include "actor_5.h"
#include "actor_6.h"
#include "actor_7.h"
#include "actor_8.h"
#include "bala.h"
#include "calibration.h"

const int NUM_POLICIES = 9;
const char* POLICY_NAMES[NUM_POLICIES] = {"deployed", "privileged_s44", "baseline_v2_s43", "isaac_baseline", "isaac_privileged",
                                          "enc1", "enc1_pen", "enc4_pen", "enc4_filt_pen"};

static inline void run_policy(int n, const float* obs, float* out) {
  switch (n) {
    case 1: actor1_forward(obs, out); break;
    case 2: actor2_forward(obs, out); break;
    case 3: actor3_forward(obs, out); break;
    case 4: actor4_forward(obs, out); break;
    case 5: actor5_forward(obs, out); break;
    case 6: actor6_forward(obs, out); break;
    case 7: actor7_forward(obs, out); break;
    case 8: actor8_forward(obs, out); break;
    default: actor0_forward(obs, out); break;
  }
}

// Fixed constants
const float TIMESTEP = 0.005f;
const float MOTOR_SCALE = 1023.0f;
const float ENC_TICKS_PER_REV = 420.0f;
const unsigned long RESET_TIME_MS = 1000;
const unsigned long HEARTBEAT_TIMEOUT_MS = 1500;
const unsigned long BAUD = 921600;
const float ENC_TICKS_TO_RADS = (2.0f * M_PI) / ENC_TICKS_PER_REV;

// Tunable parameters. Defaults are the values of the deployed sketch.
struct Param { const char* name; float value; float def; float lo; float hi; };
Param params[] = {
  {"boost",      1.0f,  1.0f,  0.2f,  2.5f},   // motor gain: scales every motor command
  {"trim_l",     1.0f,  1.0f,  0.5f,  1.5f},   // extra gain, left motor only
  {"trim_r",     1.0f,  1.0f,  0.5f,  1.5f},   // extra gain, right motor only
  {"pitch_off",  0.0f,  0.0f, -0.10f, 0.10f},  // added to pitch before the policy (+: back bias)
  {"deadband",   0.0f,  0.0f,  0.0f,  0.30f},  // ignore small motor corrections
  {"alpha",      0.0f,  0.0f,  0.0f,  0.95f},  // action low-pass (higher: smoother, more lag)
  {"comp_alpha", 0.99f, 0.99f, 0.90f, 0.999f}, // complementary filter (training used 0.99)
  {"tip_thr",    0.79f, 0.79f, 0.30f, 1.20f},  // motors stop beyond this pitch (rad)
  {"dir_l",     -1.0f, -1.0f, -1.0f,  1.0f},   // left motor direction
  {"dir_r",     -1.0f, -1.0f, -1.0f,  1.0f},   // right motor direction
  {"vel_n",      1.0f,  1.0f,  1.0f,  8.0f},   // wheel velocity = encoder counts over this many 5 ms steps (1 = original)
};
const int NUM_PARAMS = sizeof(params) / sizeof(params[0]);
enum { P_BOOST, P_TRIM_L, P_TRIM_R, P_PITCH_OFF, P_DEADBAND, P_ALPHA, P_COMP, P_TIP, P_DIR_L, P_DIR_R, P_VEL_N };
const int ENC_HIST = 9;   // encoder counts of the last 8 steps plus the current one
const int32_t ENC_DIR_LEFT = 1;
const int32_t ENC_DIR_RIGHT = 1;

// State
Bala bala;
float pitch = 0.0f;
int32_t enc_hist_left[ENC_HIST] = {0}, enc_hist_right[ENC_HIST] = {0};
int enc_pos = 0;
bool tipped = false;
bool motors_enabled = false;
bool calib_ok = false;
int policy = 0;
float action_filtered[2] = {0.0f, 0.0f};
unsigned long resume_at = 0;
unsigned long last_heartbeat = 0;
unsigned long loop_us_max = 0;
unsigned long drops = 0;
unsigned long step_count = 0;
char cmd_buf[64];
int cmd_len = 0;

static void print_params() {
  char line[256];
  int n = snprintf(line, sizeof(line), "P");
  for (int i = 0; i < NUM_PARAMS; i++)
    n += snprintf(line + n, sizeof(line) - n, ",%s=%.4f", params[i].name, params[i].value);
  Serial.println(line);
}

static void print_info() {
  Serial.printf("I,policy=%d,motors=%d,calib=%d,policies=", policy, motors_enabled ? 1 : 0, calib_ok ? 1 : 0);
  for (int i = 0; i < NUM_POLICIES; i++) Serial.printf("%s%s", i ? "|" : "", POLICY_NAMES[i]);
  Serial.print(",offsets=");
  for (int i = 0; i < 6; i++) Serial.printf("%s%ld", i ? "|" : "", (long)M5.Imu.getOffsetData(i));
  Serial.print(",limits=");
  for (int i = 0; i < NUM_PARAMS; i++)
    Serial.printf("%s%s:%.4f:%.4f:%.4f", i ? "|" : "", params[i].name, params[i].def, params[i].lo, params[i].hi);
  Serial.println();
}

static void reset_motion_state() {
  action_filtered[0] = action_filtered[1] = 0.0f;
  bala.ClearEncoder();
  for (int i = 0; i < ENC_HIST; i++) enc_hist_left[i] = enc_hist_right[i] = 0;   // the counters were just cleared
}

static void set_motors(bool on, const char* why) {
  if (on && !calib_ok) {
    Serial.println("E,refused: no IMU calibration");
    on = false;
  }
  if (on && calrun::busy()) {
    Serial.println("E,refused: calibration running");
    on = false;
  }
  if (on) calrun::discard();   // never drive with unsaved calibration values
  if (on && !motors_enabled) {
    reset_motion_state();
    resume_at = millis() + RESET_TIME_MS;   // same pause as the original after start
    last_heartbeat = millis();
  }
  if (!on) bala.SetSpeed(0, 0);
  motors_enabled = on;
  Serial.printf("E,motors %s (%s)\n", on ? "on" : "off", why);
}

static void handle_command(char* line) {
  char name[24];
  float value;
  int n;
  switch (line[0]) {
    case 'H': last_heartbeat = millis(); break;
    case 'M':
      if (sscanf(line + 1, "%d", &n) == 1) set_motors(n != 0, "host");
      break;
    case 'C': {
      if (motors_enabled) { calrun::msg("error", "Stop the motors before calibrating."); break; }
      bool changed = false;
      if (strcmp(line, "C start") == 0) calrun::start();
      else if (strcmp(line, "C save") == 0) changed = calrun::save();
      else if (strcmp(line, "C discard") == 0) calrun::discard();
      else if (strcmp(line, "C restore") == 0) changed = calrun::restore_previous();
      if (changed) {
        calib_ok = true;
        print_info();
      }
      break;
    }
    case 'Y':
      if (sscanf(line + 1, "%d", &n) == 1 && n >= 0 && n < NUM_POLICIES) {
        policy = n;
        action_filtered[0] = action_filtered[1] = 0.0f;
        Serial.printf("E,policy %d %s\n", policy, POLICY_NAMES[policy]);
      }
      break;
    case 'S':
      if (sscanf(line + 1, "%23s %f", name, &value) == 2) {
        for (int i = 0; i < NUM_PARAMS; i++) {
          if (strcmp(name, params[i].name) == 0 && isfinite(value)) {
            params[i].value = constrain(value, params[i].lo, params[i].hi);
            if (i == P_DIR_L || i == P_DIR_R) params[i].value = params[i].value < 0 ? -1.0f : 1.0f;
            if (i == P_VEL_N) params[i].value = roundf(params[i].value);
          }
        }
        print_params();
      }
      break;
    case 'D':
      for (int i = 0; i < NUM_PARAMS; i++) params[i].value = params[i].def;
      print_params();
      break;
    case '?': print_info(); print_params(); break;
    default: break;
  }
}

static void poll_serial() {
  for (int k = 0; k < 64 && Serial.available(); k++) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (cmd_len > 0) {
        cmd_buf[cmd_len] = 0;
        handle_command(cmd_buf);
      }
      cmd_len = 0;
    } else if (cmd_len < (int)sizeof(cmd_buf) - 1) {
      cmd_buf[cmd_len++] = c;
    } else {
      cmd_len = 0;   // overlong line: drop it
    }
  }
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);

  Serial.end();
  Serial.setTxBufferSize(2048);
  Serial.begin(BAUD);
  Serial.println();
  Serial.println("E,Balance bot dashboard firmware, motors off");

  M5.Imu.setCalibration(0, 0, 0);   // no automatic adjustment at run time
  calib_ok = M5.Imu.loadOffsetFromNVS();
  Serial.println(calib_ok ? "E,IMU calibration loaded" : "E,ERROR: no IMU calibration, motors disabled");

  bala.ClearEncoder();
  bala.SetSpeed(0, 0);
  print_info();
  print_params();
}

void loop() {
  unsigned long step_start = micros();
  unsigned long now = millis();

  // IMU and complementary filter, as in the original
  bool imu_fresh = M5.Imu.update();
  auto imu_data = M5.Imu.getImuData();
  float pitch_rate = -imu_data.gyro.x * (M_PI / 180.0f);
  float accel_pitch = -atan2f(imu_data.accel.y, imu_data.accel.z);
  float ca = params[P_COMP].value;
  pitch = ca * (pitch + (pitch_rate * TIMESTEP)) + ((1.0f - ca) * accel_pitch);

  // Encoders and wheel velocities
  int32_t enc_left, enc_right;
  bala.GetEncoder(&enc_left, &enc_right);
  enc_left *= ENC_DIR_LEFT;
  enc_right *= ENC_DIR_RIGHT;
  // Wheel velocity from the counts over the last vel_n steps (vel_n = 1 is the original one-step difference):
  // resolution 2.99 / vel_n rad/s, at the cost of about vel_n / 2 steps of delay.
  enc_pos = (enc_pos + 1) % ENC_HIST;
  enc_hist_left[enc_pos] = enc_left;
  enc_hist_right[enc_pos] = enc_right;
  int vn = constrain((int)lroundf(params[P_VEL_N].value), 1, ENC_HIST - 1);
  int old = (enc_pos - vn + ENC_HIST) % ENC_HIST;
  float vel_scale = ENC_TICKS_TO_RADS / (TIMESTEP * vn);
  float wheel_vel_left  = (float)(enc_left  - enc_hist_left[old])  * vel_scale;
  float wheel_vel_right = (float)(enc_right - enc_hist_right[old]) * vel_scale;
  int prev1 = (enc_pos - 1 + ENC_HIST) % ENC_HIST;   // the plain one-step difference, for the dashboard
  float raw_vel_left  = (float)(enc_left  - enc_hist_left[prev1])  * ENC_TICKS_TO_RADS / TIMESTEP;
  float raw_vel_right = (float)(enc_right - enc_hist_right[prev1]) * ENC_TICKS_TO_RADS / TIMESTEP;

  // Tip detection and recovery (non-blocking version of the original)
  if (fabsf(pitch) > params[P_TIP].value) tipped = true;
  if (tipped && fabsf(pitch) <= 0.3f) {
    tipped = false;
    pitch = 0.0f;
    reset_motion_state();
    resume_at = now + RESET_TIME_MS;
  }

  // The policy runs all the time, so the dashboard shows its output even with motors off
  float obs[ACTOR_OBS_SIZE] = {pitch + params[P_PITCH_OFF].value, pitch_rate, wheel_vel_left, wheel_vel_right};
  float action[ACTOR_ACTION_SIZE];
  run_policy(policy, obs, action);
  float act[2], raw_act[2];
  for (int i = 0; i < 2; i++) {
    float a = constrain(action[i], -1.0f, 1.0f);
    raw_act[i] = a;
    action_filtered[i] = params[P_ALPHA].value * action_filtered[i] + (1.0f - params[P_ALPHA].value) * a;
    act[i] = (fabsf(action_filtered[i]) < params[P_DEADBAND].value) ? 0.0f : action_filtered[i];
  }

  // Watchdog: the host must keep talking while motors are on
  if (motors_enabled && (now - last_heartbeat) > HEARTBEAT_TIMEOUT_MS) set_motors(false, "heartbeat lost");

  int state = 0;
  if (motors_enabled) {
    if (tipped) state = 2;
    else if (now < resume_at) state = 3;
    else state = 1;
  }
  if (state == 1) {
    float boost = params[P_BOOST].value;
    float l = act[0] * MOTOR_SCALE * boost * params[P_TRIM_L].value;
    float r = act[1] * MOTOR_SCALE * boost * params[P_TRIM_R].value;
    bala.SetSpeed((int16_t)(params[P_DIR_L].value * constrain(l, -1023.0f, 1023.0f)),
                  (int16_t)(params[P_DIR_R].value * constrain(r, -1023.0f, 1023.0f)));
  } else {
    bala.SetSpeed(0, 0);
  }

  poll_serial();
  calrun::step(imu_fresh);

  unsigned long busy = micros() - step_start;
  if (busy > loop_us_max) loop_us_max = busy;

  // Telemetry at 100 Hz, dropped (never blocking) when the serial buffer is full
  if ((++step_count & 1) == 0) {
    char line[200];
    int n = snprintf(line, sizeof(line), "T,%lu,%d,%d,%d,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%lu,%lu,%.3f,%.3f,%.4f,%.4f\n",
                     now, policy, motors_enabled ? 1 : 0, state, pitch, pitch_rate,
                     wheel_vel_left, wheel_vel_right, act[0], act[1], loop_us_max, drops,
                     raw_vel_left, raw_vel_right, raw_act[0], raw_act[1]);
    if (Serial.availableForWrite() >= n) {
      Serial.write((const uint8_t*)line, n);
      loop_us_max = 0;
    } else {
      drops++;
    }
  }
  if ((step_count % 400) == 0) {   // every 2 s
    Serial.printf("B,%d,%d\n", (int)M5.Power.getBatteryVoltage(), (int)M5.Power.getBatteryLevel());
  }

  while (micros() - step_start < (unsigned long)(TIMESTEP * 1e6f));
}
