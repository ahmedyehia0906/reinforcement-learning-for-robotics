# SPDX-License-Identifier: Apache-2.0
"""
Local dashboard for the balance bot: bridges the robot's serial port to a web page.

    python dashboard_server.py [--port COM6] [--http 8765]
    python dashboard_server.py --replay ../results/hardware/privileged_s44.csv    (no robot: loops a recorded log)
    then open http://127.0.0.1:8765

Needs pyserial only. Listens on 127.0.0.1, so only this PC can reach it. Recordings are written to
hardware_logs/ as CSV, one row per telemetry line (100 Hz) with the tuning parameters in force at that moment.
"""
import argparse
import json
import queue
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE.parent / "hardware_logs"
COMMAND = re.compile(r"^(M [01]|Y [0-9]|S [a-z_]{1,16} -?[0-9]{1,6}(\.[0-9]{1,6})?|C (start|save|discard|restore)|D|H|\?)$")
FIELDS = ["t_ms", "policy", "motors", "state", "pitch", "pitch_rate", "wheel_vel_left", "wheel_vel_right",
          "action_left", "action_right", "loop_us_max", "drops", "raw_vel_left", "raw_vel_right", "raw_action_left", "raw_action_right"]


class Bridge:
    def __init__(self, port, baud):
        self.port, self.baud = port, baud
        self.ser = None
        self.lock = threading.Lock()
        self.rec_lock = threading.RLock()   # recording is written by the reader thread, started/stopped by HTTP threads
        self.clients = []
        self.params, self.info = {}, {}
        self.battery = None
        self.last = None
        self.cal = {}        # the calibration in progress
        self.record = None   # (file, writer-lock, path)
        self.rows = 0
        self.stop = False
        self.replaying = False

    def broadcast(self, message):
        text = json.dumps(message)
        for q in list(self.clients):
            try:
                q.put_nowait(text)
            except queue.Full:
                pass

    def send(self, line):
        with self.lock:
            if self.replaying:
                return   # replay mode: commands are ignored
            if self.ser is None or not self.ser.is_open:
                raise RuntimeError("robot not connected")
            self.ser.write((line + "\n").encode())

    def status(self):
        return {"connected": self.replaying or (self.ser is not None and self.ser.is_open), "port": self.port,
                "recording": str(self.record[2].name) if self.record else None, "rows": self.rows}

    def handle(self, line):
        kind = line[:2]
        if kind == "T,":
            v = line.split(",")[1:]
            if len(v) not in (12, len(FIELDS)):    # 12 = older firmware without the raw signals
                return
            try:
                row = [int(v[0]), int(v[1]), int(v[2]), int(v[3])] + [float(x) for x in v[4:10]] + [int(v[10]), int(v[11])]
                row += [float(x) for x in v[12:16]] if len(v) == len(FIELDS) else [row[6], row[7], row[8], row[9]]
            except ValueError:
                return
            self.last = row
            self.broadcast({"k": "T", "v": row})
            with self.rec_lock:
                if self.record:
                    p = self.params
                    extra = [p.get(k, "") for k in PARAM_COLUMNS]
                    self.record[0].write(",".join(str(x) for x in row + extra) + "\n")
                    self.rows += 1
        elif kind == "P,":
            self.params = {k: float(x) for k, x in (item.split("=") for item in line.split(",")[1:])}
            self.broadcast({"k": "P", "v": self.params})
        elif kind == "I,":
            info = dict(item.split("=", 1) for item in line.split(",")[1:] if "=" in item)
            self.info = info
            self.broadcast({"k": "I", "v": info})
        elif kind == "K,":
            self.calibration(line.split(",")[1:])
        elif kind == "B,":
            mv, level = line.split(",")[1:3]
            self.battery = {"mv": int(mv), "level": int(level)}
            self.broadcast({"k": "B", "v": self.battery})
        elif kind == "E,":
            self.broadcast({"k": "E", "v": line[2:], "time": time.time()})
            with self.rec_lock:
                if self.record:
                    self.record[0].write(f"# event {self.last[0] if self.last else ''}: {line[2:]}\n")

    def calibration(self, v):
        """Forward calibration lines to the page; keep a report of every calibration saved on the robot."""
        if v[0] == "state":
            data = {"kind": "state", "state": v[1], "progress": float(v[2])}
        elif v[0] == "result":
            nums = [float(x) for x in v[3:]]
            data = {"kind": "result", "problems": int(v[1]), "n": int(v[2]), "mean_raw": nums[0:6], "std_raw": nums[6:12],
                    "old": [int(x) for x in nums[12:18]], "new": [int(x) for x in nums[18:24]]}
            self.cal = dict(data)
        elif v[0] == "check":
            data = {"kind": "check", "ok": int(v[1]), "mean": [float(x) for x in v[2:8]]}
            self.cal["check"] = data["mean"]
        else:
            data = {"kind": "msg", "level": v[1], "text": ",".join(v[2:])}
            if v[1] == "saved" and "check" in self.cal:
                LOG_DIR.mkdir(exist_ok=True)
                path = LOG_DIR / f"calibration_{datetime.now():%Y%m%d_%H%M%S}.json"
                path.write_text(json.dumps(dict(self.cal, saved=datetime.now().isoformat(timespec="seconds")), indent=1))
                data["text"] += f" Report: hardware_logs/{path.name}"
                self.cal = {}
        self.broadcast({"k": "K", "v": data})

    def start_record(self, label):
        if self.record:
            self.stop_record()
        LOG_DIR.mkdir(exist_ok=True)
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", label)[:40] or "run"
        path = LOG_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{label}.csv"
        f = open(path, "w", buffering=1)
        f.write(f"# label {label}; started {datetime.now().isoformat(timespec='seconds')}; "
                f"policies {self.info.get('policies', '')}\n")
        f.write(",".join(FIELDS + PARAM_COLUMNS) + "\n")
        with self.rec_lock:
            self.record, self.rows = (f, None, path), 0
        self.broadcast({"k": "S", "v": self.status()})
        return path

    def stop_record(self):
        with self.rec_lock:
            if not self.record:
                return None
            self.record[0].close()
            path = self.record[2]
            self.record = None
        self.broadcast({"k": "S", "v": self.status()})
        return path

    def replay(self, path):
        """Stream a recorded CSV (100 Hz, looped) as if it came from the robot. Commands are refused."""
        lines = [l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]
        names, rows = lines[0].split(","), [l.split(",") for l in lines[1:]]
        first = dict(zip(names, rows[0]))
        tel_cols = [names.index(k) for k in FIELDS if k in names]   # older logs have no raw_* columns
        self.info = {"policies": "deployed|privileged_s44|baseline_v2_s43|isaac_baseline|isaac_privileged|enc1|enc1_pen|enc4_pen|enc4_filt_pen", "firmware": "replay"}
        self.params = {k: float(first[k]) for k in PARAM_COLUMNS if k in first}
        self.replaying = True
        while not self.stop:
            self.broadcast({"k": "S", "v": self.status()})
            self.broadcast({"k": "I", "v": self.info})
            self.broadcast({"k": "P", "v": self.params})
            t0 = time.time()
            for i, r in enumerate(rows):
                self.handle("T," + ",".join(r[i] for i in tel_cols))
                time.sleep(max(0.0, t0 + (i + 1) * 0.01 - time.time()))

    def reader(self):
        while not self.stop:
            try:
                if self.ser is None or not self.ser.is_open:
                    self.ser = serial.Serial(self.port, self.baud, timeout=0.5)
                    time.sleep(2.5)   # opening the port may reset the board
                    self.broadcast({"k": "S", "v": self.status()})
                    self.send("?")
                line = self.ser.readline().decode(errors="replace").strip()
                if line:
                    self.handle(line)
            except (serial.SerialException, OSError, RuntimeError):
                if self.ser is not None:
                    try:
                        self.ser.close()
                    except Exception:
                        pass
                self.ser = None
                self.broadcast({"k": "S", "v": self.status()})
                time.sleep(1.0)
            except ValueError:
                pass


PARAM_COLUMNS = ["boost", "trim_l", "trim_r", "pitch_off", "deadband", "alpha", "comp_alpha", "tip_thr", "dir_l", "dir_r", "vel_n"]
bridge = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.reply(200, (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/events":
            self.events()
        elif self.path == "/state":
            self.reply(200, json.dumps({"status": bridge.status(), "params": bridge.params, "info": bridge.info,
                                        "battery": bridge.battery}))
        elif self.path == "/logs":
            files = sorted(LOG_DIR.glob("*.csv"), reverse=True) if LOG_DIR.exists() else []
            self.reply(200, json.dumps([{"name": f.name, "kb": f.stat().st_size // 1024} for f in files]))
        elif self.path.startswith("/logs/") and re.fullmatch(r"/logs/[A-Za-z0-9_.-]+\.csv", self.path):
            f = LOG_DIR / self.path[6:]
            if f.exists():
                self.reply(200, f.read_bytes(), "text/csv")
            else:
                self.reply(404, "{}")
        else:
            self.reply(404, "{}")

    def do_POST(self):
        text = self.body().strip()
        try:
            if self.path == "/cmd":
                if not COMMAND.match(text):
                    return self.reply(400, json.dumps({"error": "bad command"}))
                bridge.send(text)
                self.reply(200, "{}")
            elif self.path == "/record":
                req = json.loads(text)
                if req.get("action") == "start":
                    path = bridge.start_record(req.get("label", ""))
                else:
                    path = bridge.stop_record()
                self.reply(200, json.dumps({"file": path.name if path else None, "rows": bridge.rows}))
            else:
                self.reply(404, "{}")
        except Exception as e:
            self.reply(500, json.dumps({"error": str(e)}))

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        q = queue.Queue(maxsize=2000)
        bridge.clients.append(q)
        try:
            for message in ({"k": "S", "v": bridge.status()}, {"k": "I", "v": bridge.info}, {"k": "P", "v": bridge.params}):
                self.wfile.write(f"data: {json.dumps(message)}\n\n".encode())
            while True:
                try:
                    self.wfile.write(f"data: {q.get(timeout=5)}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            bridge.clients.remove(q)


def main():
    global bridge
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--http", type=int, default=8765)
    parser.add_argument("--replay", help="CSV log to loop instead of opening a serial port")
    args = parser.parse_args()
    bridge = Bridge("replay" if args.replay else args.port, args.baud)
    bridge.replaying = bool(args.replay)
    threading.Thread(target=bridge.replay if args.replay else bridge.reader,
                     args=(args.replay,) if args.replay else (), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.http), Handler)
    server.daemon_threads = True
    print(f"Dashboard on http://127.0.0.1:{args.http}  (robot on {args.port}); Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            bridge.send("M 0")
        except Exception:
            pass
        bridge.stop_record()
        bridge.stop = True


if __name__ == "__main__":
    main()
