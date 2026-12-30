"""Adds or removes the nightly job in Windows Task Scheduler."""
import base64
import subprocess
import sys
from pathlib import Path

TASK_NAME = "Customer Churn Agent"
ROOT = Path(__file__).resolve().parent.parent


def _powershell(script: str) -> str:
    encoded = base64.b64encode(("$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';"
                                + script).encode("utf-16-le")).decode()
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError((done.stderr or done.stdout).strip()[:500])
    return done.stdout.strip()


def _quote(text) -> str:
    return "'" + str(text).replace("'", "''") + "'"


def install(at: str, name=TASK_NAME) -> str:
    if sys.platform != "win32":
        hour, minute = at.split(":")
        return ("Add this line with `crontab -e`:\n"
                f"{int(minute)} {int(hour)} * * * cd '{ROOT}' && '{sys.executable}' run_nightly.py --log")
    # pythonw runs without opening a window
    python = Path(sys.executable).with_name("pythonw.exe")
    python = python if python.exists() else Path(sys.executable)
    _powershell(f"""
$action = New-ScheduledTaskAction -Execute {_quote(python)} -Argument 'run_nightly.py --log' -WorkingDirectory {_quote(ROOT)}
$trigger = New-ScheduledTaskTrigger -Daily -At {_quote(at)}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName {_quote(name)} -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
""")
    return (f"Scheduled every day at {at}. If the computer is off then, it runs once it is back on.\n"
            f"Results are written to {ROOT / 'logs' / 'nightly.log'}")


def remove(name=TASK_NAME) -> str:
    if sys.platform != "win32":
        return "Remove the line with `crontab -e`."
    _powershell(f"Unregister-ScheduledTask -TaskName {_quote(name)} -Confirm:$false")
    return "Removed the scheduled job."
