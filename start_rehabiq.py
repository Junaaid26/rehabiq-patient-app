#!/usr/bin/env python3
"""
RehabIQ One-Command Development Launcher
========================================
Usage:
    python3 start_rehabiq.py

Starts and coordinates the full RehabIQ stack in a single terminal:
  1. FastAPI Backend       -> http://0.0.0.0:8000 (preserves existing SQLite DB)
  2. Therapist Dashboard   -> http://localhost:5173
  3. React Native Metro    -> http://0.0.0.0:8081
  4. Patient Mobile App    -> Builds, installs, and launches on connected iPhone 15 Pro Max

Optional flags:
    --skip-ios   Start backend, dashboard, and Metro without building/launching iOS
    --check      Verify prerequisites, ports, database, and connected iPhone, then exit
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


APP_ROOT = Path(__file__).resolve().parent
DASHBOARD_ROOT = Path(
    os.environ.get(
        "REHABIQ_DASHBOARD_DIR",
        str(APP_ROOT.parent / "RehabIQ-Therapist-Dashboard"),
    )
)
DB_PATH = Path(os.environ.get("REHABIQ_DB_PATH", str(APP_ROOT / "rehabiq_local.db")))
LOG_DIR = APP_ROOT / ".rehabiq_logs"

BACKEND_PORT = 8000
DASHBOARD_PORT = 5173
METRO_PORT = 8081
TARGET_IPHONE_NAME = os.environ.get("REHABIQ_IOS_DEVICE", "iPhone 15 Pro Max")


class ManagedProcess:
    def __init__(self, name: str, proc: subprocess.Popen, log_file):
        self.name = name
        self.proc = proc
        self.log_file = log_file


MANAGED_CHILDREN: List[ManagedProcess] = []
_SHUTTING_DOWN = False


def log_info(msg: str) -> None:
    print(f"[RehabIQ] {msg}", flush=True)


def log_ok(msg: str) -> None:
    print(f"[  OK   ] {msg}", flush=True)


def log_warn(msg: str) -> None:
    print(f"[ WARN  ] {msg}", flush=True)


def log_err(msg: str) -> None:
    print(f"[ ERROR ] {msg}", file=sys.stderr, flush=True)


def get_lan_ip() -> str:
    for iface in ("en0", "en1"):
        try:
            out = subprocess.check_output(
                ["ipconfig", "getifaddr", iface],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return "127.0.0.1"


def is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def http_check(url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except urllib.error.HTTPError as exc:
        return 200 <= exc.code < 500
    except Exception:
        return False


def wait_for_service(
    name: str,
    port: int,
    url: str,
    proc: Optional[subprocess.Popen],
    timeout_sec: int = 45,
) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            log_err(f"{name} exited unexpectedly with code {proc.returncode}.")
            return False
        if is_port_open(port) and http_check(url, timeout=1.5):
            return True
        time.sleep(0.5)
    return False


def find_uvicorn_cmd() -> Optional[List[str]]:
    venv_uvicorn = APP_ROOT / ".venv" / "bin" / "uvicorn"
    if venv_uvicorn.exists():
        return [str(venv_uvicorn)]
    venv_python = APP_ROOT / ".venv" / "bin" / "python"
    if venv_python.exists():
        return [str(venv_python), "-m", "uvicorn"]
    sys_uvicorn = shutil.which("uvicorn")
    if sys_uvicorn:
        return [sys_uvicorn]
    return None


def detect_connected_iphone(preferred_name: str = TARGET_IPHONE_NAME) -> Optional[Tuple[str, str]]:
    """
    Returns (device_name, udid) for a connected physical iPhone, preferring
    `preferred_name` (e.g. 'iPhone 15 Pro Max').
    """
    # 1. Try modern Xcode `xcrun devicectl list devices --json-output`
    tmp_json = None
    try:
        fd, tmp_json = tempfile.mkstemp(prefix="rehabiq_devices_", suffix=".json")
        os.close(fd)
        res = subprocess.run(
            ["xcrun", "devicectl", "list", "devices", "--json-output", tmp_json],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        if res.returncode == 0 and os.path.exists(tmp_json):
            with open(tmp_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            devices = data.get("result", {}).get("devices", [])
            candidates: List[Tuple[str, str]] = []
            for d in devices:
                props = d.get("deviceProperties", {})
                hw = d.get("hardwareProperties", {})
                conn = d.get("connectionProperties", {})
                platform = str(hw.get("platform", "")).lower()
                if "ios" not in platform and "iphone" not in str(hw.get("productType", "")).lower():
                    continue
                tunnel_state = str(conn.get("tunnelState", "")).lower()
                transport = str(conn.get("transportType", "")).lower()
                if not transport and tunnel_state in ("unavailable", ""):
                    continue
                name = str(props.get("name") or hw.get("marketingName") or "iPhone")
                udid = str(hw.get("udid") or d.get("identifier") or "")
                if udid:
                    candidates.append((name, udid))
            for name, udid in candidates:
                if preferred_name.lower() in name.lower():
                    return (name, udid)
            if candidates:
                return candidates[0]
    except Exception:
        pass
    finally:
        if tmp_json and os.path.exists(tmp_json):
            try:
                os.remove(tmp_json)
            except OSError:
                pass

    # 2. Fallback: `xcrun xctrace list devices`
    try:
        out = subprocess.check_output(
            ["xcrun", "xctrace", "list", "devices"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        )
        in_devices_section = False
        candidates = []
        for line in out.splitlines():
            stripped = line.strip()
            if stripped == "== Devices ==":
                in_devices_section = True
                continue
            if stripped.startswith("== ") and in_devices_section:
                break
            if not in_devices_section or "iPhone" not in stripped:
                continue
            match = re.match(r"^(.*?)\s+\([^)]+\)\s+\(([A-Fa-f0-9-]+)\)$", stripped)
            if match:
                candidates.append((match.group(1).strip(), match.group(2).strip()))
        for name, udid in candidates:
            if preferred_name.lower() in name.lower():
                return (name, udid)
        if candidates:
            return candidates[0]
    except Exception:
        pass

    return None


def spawn_managed(
    name: str,
    cmd: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name.lower().replace(' ', '_')}.log"
    log_file = open(log_path, "ab")
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=full_env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    MANAGED_CHILDREN.append(ManagedProcess(name=name, proc=proc, log_file=log_file))
    return proc


def stop_managed_children() -> None:
    global _SHUTTING_DOWN
    if _SHUTTING_DOWN:
        return
    _SHUTTING_DOWN = True
    if not MANAGED_CHILDREN:
        return

    print("", flush=True)
    log_info("Stopping RehabIQ child services cleanly...")
    for item in reversed(MANAGED_CHILDREN):
        if item.proc.poll() is None:
            try:
                os.killpg(os.getpgid(item.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                item.proc.terminate()

    deadline = time.time() + 4.0
    for item in reversed(MANAGED_CHILDREN):
        remaining = max(0.1, deadline - time.time())
        if item.proc.poll() is None:
            try:
                item.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(item.proc.pid), signal.SIGKILL)
                except Exception:
                    item.proc.kill()
        try:
            item.log_file.close()
        except Exception:
            pass
        log_ok(f"Stopped {item.name}")


def _signal_handler(signum, _frame) -> None:
    stop_managed_children()
    sys.exit(0)


def check_prerequisites(skip_ios: bool) -> bool:
    ok = True
    uvicorn_cmd = find_uvicorn_cmd()
    if not uvicorn_cmd:
        log_err("uvicorn not found. Activate or create .venv with FastAPI/uvicorn installed.")
        ok = False
    else:
        log_ok(f"Python backend runner: {' '.join(uvicorn_cmd)}")

    for tool in ("node", "npm", "npx"):
        path = shutil.which(tool)
        if not path:
            log_err(f"Required tool '{tool}' is not on PATH.")
            ok = False
        else:
            log_ok(f"{tool}: {path}")

    if not DASHBOARD_ROOT.exists():
        log_err(f"Therapist Dashboard directory not found at: {DASHBOARD_ROOT}")
        ok = False
    elif not (DASHBOARD_ROOT / "node_modules").exists():
        log_warn(f"Dashboard node_modules missing at {DASHBOARD_ROOT / 'node_modules'} (run npm install once).")
    else:
        log_ok(f"Therapist Dashboard: {DASHBOARD_ROOT}")

    if DB_PATH.exists():
        size_kb = DB_PATH.stat().st_size // 1024
        log_ok(f"SQLite Database preserved: {DB_PATH} ({size_kb} KB)")
    else:
        log_warn(f"Database {DB_PATH} does not exist yet; FastAPI will initialize it on startup.")

    if not skip_ios:
        xcrun = shutil.which("xcrun")
        if not xcrun:
            log_warn("xcrun not found — iOS device launch will be skipped.")
        else:
            log_ok(f"Xcode CLI tools: {xcrun}")

    return ok


def check_api_client_lan_ip(lan_ip: str) -> None:
    api_client_path = APP_ROOT / "src" / "services" / "api" / "apiClient.ts"
    if not api_client_path.exists():
        return
    try:
        text = api_client_path.read_text(encoding="utf-8")
        m = re.search(r"http://(\d+\.\d+\.\d+\.\d+):8000/api/v1", text)
        if m and m.group(1) != lan_ip and lan_ip != "127.0.0.1":
            log_warn(
                f"Current Mac Wi-Fi IP is {lan_ip}, while apiClient.ts points to {m.group(1)}:8000. "
                "Update src/services/api/apiClient.ts if your iPhone cannot reach the backend."
            )
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the complete RehabIQ development stack.")
    parser.add_argument(
        "--skip-ios",
        action="store_true",
        help="Start Backend, Therapist Dashboard, and Metro without building/launching iOS.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify prerequisites, ports, database, and connected iPhone, then exit.",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    print("=" * 68)
    print("  RehabIQ — Unified Development Launcher")
    print("=" * 68)

    if not check_prerequisites(skip_ios=args.skip_ios):
        return 1

    lan_ip = get_lan_ip()
    log_info(f"Detected Mac LAN IP: {lan_ip}")
    check_api_client_lan_ip(lan_ip)

    iphone = detect_connected_iphone() if not args.skip_ios else None
    if iphone:
        log_ok(f"Connected iPhone detected: {iphone[0]} ({iphone[1]})")
    elif not args.skip_ios:
        log_warn(
            f"No connected physical iPhone detected (looking for '{TARGET_IPHONE_NAME}'). "
            "Connect and unlock your iPhone via USB/Wi-Fi to auto-launch the iOS app."
        )

    if args.check:
        log_info(
            f"Port status -> 8000 (Backend): {'OPEN' if is_port_open(BACKEND_PORT) else 'FREE'}, "
            f"5173 (Dashboard): {'OPEN' if is_port_open(DASHBOARD_PORT) else 'FREE'}, "
            f"8081 (Metro): {'OPEN' if is_port_open(METRO_PORT) else 'FREE'}"
        )
        log_ok("Prerequisite check completed.")
        return 0

    try:
        # 1. FastAPI Backend (port 8000)
        if is_port_open(BACKEND_PORT) and http_check(f"http://127.0.0.1:{BACKEND_PORT}/docs"):
            log_ok(f"FastAPI Backend already running on port {BACKEND_PORT} (reusing).")
        else:
            uvicorn_cmd = find_uvicorn_cmd()
            assert uvicorn_cmd is not None
            log_info(f"Starting FastAPI Backend on 0.0.0.0:{BACKEND_PORT}...")
            backend_proc = spawn_managed(
                "FastAPI Backend",
                [
                    *uvicorn_cmd,
                    "backend.app.main:app",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(BACKEND_PORT),
                ],
                cwd=APP_ROOT,
                env={"DATABASE_URL": f"sqlite:///{DB_PATH}"},
            )
            if not wait_for_service(
                "FastAPI Backend",
                BACKEND_PORT,
                f"http://127.0.0.1:{BACKEND_PORT}/docs",
                backend_proc,
                timeout_sec=35,
            ):
                log_err(f"FastAPI Backend failed to start. Check {LOG_DIR / 'fastapi_backend.log'}")
                stop_managed_children()
                return 1
            log_ok(f"FastAPI Backend ready -> http://{lan_ip}:{BACKEND_PORT}/api/v1")

        # 2. Therapist Dashboard (port 5173)
        if is_port_open(DASHBOARD_PORT) and http_check(f"http://127.0.0.1:{DASHBOARD_PORT}"):
            log_ok(f"Therapist Dashboard already running on port {DASHBOARD_PORT} (reusing).")
        else:
            log_info(f"Starting Therapist Dashboard on port {DASHBOARD_PORT}...")
            dash_proc = spawn_managed(
                "Therapist Dashboard",
                ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", str(DASHBOARD_PORT)],
                cwd=DASHBOARD_ROOT,
            )
            if not wait_for_service(
                "Therapist Dashboard",
                DASHBOARD_PORT,
                f"http://127.0.0.1:{DASHBOARD_PORT}",
                dash_proc,
                timeout_sec=40,
            ):
                log_err(
                    f"Therapist Dashboard failed to start. Check {LOG_DIR / 'therapist_dashboard.log'}"
                )
                stop_managed_children()
                return 1
            log_ok(f"Therapist Dashboard ready -> http://localhost:{DASHBOARD_PORT}")

        # 3. React Native Metro Bundler (port 8081)
        if is_port_open(METRO_PORT) and http_check(f"http://127.0.0.1:{METRO_PORT}/status"):
            log_ok(f"React Native Metro already running on port {METRO_PORT} (reusing).")
        else:
            log_info(f"Starting React Native Metro on 0.0.0.0:{METRO_PORT}...")
            metro_proc = spawn_managed(
                "React Native Metro",
                ["npx", "react-native", "start", "--host", "0.0.0.0", "--port", str(METRO_PORT)],
                cwd=APP_ROOT,
                env={"REACT_NATIVE_PACKAGER_HOSTNAME": lan_ip},
            )
            if not wait_for_service(
                "React Native Metro",
                METRO_PORT,
                f"http://127.0.0.1:{METRO_PORT}/status",
                metro_proc,
                timeout_sec=45,
            ):
                log_err(f"Metro failed to start. Check {LOG_DIR / 'react_native_metro.log'}")
                stop_managed_children()
                return 1
            log_ok(f"React Native Metro ready -> http://{lan_ip}:{METRO_PORT}")

        # 4. Build, install & launch Patient App on connected iPhone 15 Pro Max
        ios_status = "Skipped (--skip-ios)"
        if not args.skip_ios:
            if iphone:
                dev_name, dev_udid = iphone
                log_info(f"Building, installing, and launching Patient App on {dev_name} ({dev_udid})...")
                ios_res = subprocess.run(
                    [
                        "npx",
                        "react-native",
                        "run-ios",
                        "--udid",
                        dev_udid,
                        "--no-packager",
                    ],
                    cwd=str(APP_ROOT),
                    env={**os.environ, "REACT_NATIVE_PACKAGER_HOSTNAME": lan_ip},
                )
                if ios_res.returncode == 0:
                    ios_status = f"Launched on {dev_name}"
                    log_ok(ios_status)
                else:
                    ios_status = f"iOS launch failed (exit {ios_res.returncode}) — check device unlock/signing"
                    log_warn(ios_status)
            else:
                ios_status = f"Device '{TARGET_IPHONE_NAME}' not connected — backend/dashboard/Metro remain running"
                log_warn(ios_status)

        print("\n" + "=" * 68)
        print("  RehabIQ Stack Running")
        print("-" * 68)
        print(f"  FastAPI Backend     : http://127.0.0.1:{BACKEND_PORT}/api/v1")
        print(f"  Backend (LAN)       : http://{lan_ip}:{BACKEND_PORT}/api/v1")
        print(f"  API Docs            : http://127.0.0.1:{BACKEND_PORT}/docs")
        print(f"  Therapist Dashboard : http://localhost:{DASHBOARD_PORT}")
        print(f"  Metro Bundler       : http://{lan_ip}:{METRO_PORT}")
        print(f"  SQLite Database     : {DB_PATH}")
        print(f"  iOS Patient App     : {ios_status}")
        print(f"  Service Logs        : {LOG_DIR}")
        print("-" * 68)
        if MANAGED_CHILDREN:
            print("  Press Ctrl+C to stop services started by this launcher.")
        else:
            print("  All services were already running externally; exiting launcher.")
            print("=" * 68)
            return 0
        print("=" * 68 + "\n", flush=True)

        # Keep alive while monitoring managed children
        while True:
            for item in MANAGED_CHILDREN:
                code = item.proc.poll()
                if code is not None:
                    log_warn(f"{item.name} stopped unexpectedly (exit code {code}).")
                    stop_managed_children()
                    return 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop_managed_children()
        return 0


if __name__ == "__main__":
    sys.exit(main())
