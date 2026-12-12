"""Run the collector under macOS launchd with sleep prevention and crash restart.

Start:  python collector_service.py start --futures-venue bybit
Check:  python collector_service.py status
Stop:   python collector_service.py stop

The job is loaded for the current login session. After a reboot, run start again.
Keep the Mac plugged in with its lid open. caffeinate inhibits idle sleep, not
shutdown or lid-close sleep. Only public market data is requested.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path

import collector as c
import data_quality


def service_label(output):
    suffix = hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()[:12]
    return f"local.raven.collector.{suffix}"


def service_config(output, futures_venue):
    output = Path(output).resolve()
    root = Path(__file__).resolve().parent
    return dict(
        Label=service_label(output),
        ProgramArguments=["/usr/bin/caffeinate", "-is", sys.executable,
                          str(root / "collector.py"), "--output", str(output),
                          "--futures-venue", futures_venue, "--flush-seconds", "30"],
        WorkingDirectory=str(root), EnvironmentVariables={"PYTHONUNBUFFERED": "1"},
        RunAtLoad=True, KeepAlive=True, ThrottleInterval=15, ExitTimeOut=120,
        ProcessType="Background", StandardOutPath=str(output / "collector.log"),
        StandardErrorPath=str(output / "collector-errors.log"),
    )


def launchctl(*args, check=True):
    result = subprocess.run(["/bin/launchctl", *args], text=True, capture_output=True,
                            timeout=150 if args[0] == "bootout" else 15)
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result


def service_health(output, target):
    """A loaded job is not proof of life; the healthy PID must belong to this job."""
    job = launchctl("print", target, check=False)
    result = data_quality.check_live(output)
    pid = re.search(r"^\s*pid = (\d+)\s*$", job.stdout, flags=re.MULTILINE)
    if job.returncode or pid is None or int(pid[1]) != result["health"].get("pid"):
        result["issues"].append("health report does not belong to the running launchd job")
        result["ok"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("start", "status", "stop"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--futures-venue", choices=("binance", "bybit"), default="binance")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("This service helper is for macOS; run collector.py directly on Linux.")
    output = args.output.resolve()
    target = f"gui/{os.getuid()}/{service_label(output)}"
    try:
        present = launchctl("print", target, check=False).returncode == 0
        if args.action == "start":
            if present:
                path = output / "collector-service.plist"
                settings = plistlib.loads(path.read_bytes())["ProgramArguments"]
                venue = settings[settings.index("--futures-venue") + 1]
                if venue != args.futures_venue:
                    raise ValueError(f"loaded venue is {venue}; stop before switching to {args.futures_venue}")
                result = service_health(output, target)
                print("Service already loaded:", "HEALTHY" if result["ok"] else "UNHEALTHY")
                for issue in result["issues"]:
                    print("-", issue)
                return 0 if result["ok"] else 1
            # Refuse to compete with an existing foreground collector.
            with c.output_lock(output):
                pass
            path = output / "collector-service.plist"
            path.write_bytes(plistlib.dumps(service_config(output, args.futures_venue)))
            launchctl("bootstrap", f"gui/{os.getuid()}", str(path))
            print(f"Started {target}; perpetual venue={args.futures_venue}.")
            print(f"Logs: {output / 'collector.log'}")
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                try:
                    result = service_health(output, target)
                    if result["ok"]:
                        print("HEALTHY: all four streams have persisted recent data.")
                        return 0
                except (OSError, ValueError):
                    pass  # Startup has not published its first health report yet.
                time.sleep(0.5)
            print("Job remains loaded but did not become healthy within 45 seconds; inspect its logs.")
            return 1
        if args.action == "stop":
            if not present:
                print("Service is not loaded.")
                return 0
            launchctl("bootout", target)
            deadline = time.monotonic() + 125
            while True:
                try:
                    with c.output_lock(output):
                        pass
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Collector has not released its lock after stop")
                    time.sleep(0.2)
            _, health = data_quality.latest_health(output)
            if health["status"] not in ("stopped", "incomplete") or any(
                    s["accepted"] != s["written"] for s in health["streams"].values()):
                raise RuntimeError("job unloaded, but final diagnostics do not confirm a complete queue drain")
            print("Stopped service; queue drained and output lock released.")
            return 0
        result = service_health(output, target)
        print("Service loaded:" if present else "Service not loaded:", target)
        print("HEALTHY" if present and result["ok"] else "UNHEALTHY")
        for name, stream in result["health"]["streams"].items():
            print(f'{name}: {stream["written"]:,} persisted rows; {stream["state"]}')
        for problem in result["issues"]:
            print("-", problem)
        return 0 if present and result["ok"] else 1
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Service error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
