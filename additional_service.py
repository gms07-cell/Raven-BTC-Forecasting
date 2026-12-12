"""Separate macOS service for additional_collector; never controls the original job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import time

from additional_collector import DEFAULT_OUTPUT, ROOT, metadata_status, output_lock


def label(output):
    return "local.raven.additional." + hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()[:12]


def launch(*args):
    return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True, timeout=30)


def wait_stopped(output, target, timeout=60):
    """bootout returns before the old process necessarily finishes draining."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if launch("print", target).returncode == 0:
                raise RuntimeError("additional job still unloading")
            with output_lock(output):
                pass
            return
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise RuntimeError("additional service did not release its output lock") from None
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "status", "stop"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT / "data" or not output.is_relative_to(ROOT / "data"):
        parser.error("additional output must be a separate subdirectory of data")
    if sys.platform != "darwin":
        parser.error("macOS service only")
    target = f"gui/{os.getuid()}/{label(output)}"
    loaded = launch("print", target).returncode == 0
    if args.action == "stop":
        if loaded and launch("bootout", target).returncode:
            raise RuntimeError("additional service could not stop")
        wait_stopped(output, target)
        print("Additional service unloaded; original job untouched.")
    elif args.action == "start":
        if (output / "PAUSED_RESOURCE.json").exists():
            raise RuntimeError("review resource pause before restarting")
        if not loaded:
            with output_lock(output):
                pass
            config = dict(Label=label(output), ProgramArguments=["/usr/bin/caffeinate", "-is", sys.executable,
                          str(ROOT / "additional_collector.py"), "run", "--output", str(output)],
                          WorkingDirectory=str(ROOT), EnvironmentVariables={"PYTHONUNBUFFERED": "1"},
                          RunAtLoad=True, KeepAlive={"SuccessfulExit": False}, ThrottleInterval=60,
                          ExitTimeOut=60, ProcessType="Standard", Nice=10,
                          StandardOutPath=str(output / "service.log"), StandardErrorPath=str(output / "errors.log"))
            path = output / "service.plist"
            path.write_bytes(plistlib.dumps(config))
            result = launch("bootstrap", f"gui/{os.getuid()}", str(path))
            if result.returncode:
                raise RuntimeError("additional launchd bootstrap failed: " + result.stderr)
        print("Additional job loaded. This alone does not establish persisted collection.")
    else:
        print(json.dumps({"loaded": loaded, **metadata_status(output)}, indent=2))


if __name__ == "__main__":
    main()
