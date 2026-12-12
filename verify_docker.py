"""From the extracted folder, run python verify_docker.py with Docker running."""
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def docker(*args, source=None, timeout=120):
    """Keep stdout and stderr together so Uvicorn startup and requests are visible."""
    result = subprocess.run(["docker", *args], cwd=ROOT, input=source, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=timeout)
    print(result.stdout, flush=True)
    result.check_returncode()
    return result.stdout


def check_logs(logs):
    # Every validation case must reach the server. A fresh instance has no prior traffic.
    for route, successes in (("price", 4), ("gear", 5)):
        codes = re.findall(r'"POST /predict/' + route + r' HTTP/1\.[01]" (\d{3})', logs)
        if sorted(codes) != ["200"] * successes + ["422"] * 10:
            raise RuntimeError(f"Unexpected {route} HTTP status counts: {codes}")


def main():
    docker("version", timeout=30)
    image = "ai305-cars:verification"
    docker("build", "-t", image, ".", timeout=1200)
    image_id = docker("image", "inspect", "--format", "{{.Id}}", image).strip().splitlines()[-1]
    # Use the immutable ID and a new private container. No host port conflicts.
    cid = docker("run", "-d", "--network", "none", image_id).strip().splitlines()[-1]
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise RuntimeError("Docker did not return a container ID")
    try:
        try:
            # Send the tests through stdin. The client runs inside the container
            # and sends HTTP requests to Uvicorn on its own loopback interface.
            tests = docker("exec", "-i", cid, "python", "-",
                           source=(ROOT / "test_api.py").read_text(encoding="utf-8"))
        finally:
            logs = docker("logs", cid)
        check_logs(logs)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report = ROOT / f"docker-evidence-{timestamp}.txt"
        report.write_text(f"UTC {timestamp}\nImage {image_id}\nContainer {cid}\n"
                          f"{tests}\nDocker logs\n{logs}", encoding="utf-8")
        print("Verified 9 predictions and 20 rejected requests.", report)
    finally:
        docker("rm", "-f", cid)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        sys.exit(f"Missing file or command ({error.filename}). Check Docker and the extracted folder.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError) as error:
        sys.exit(f"Docker verification incomplete. {error}")
