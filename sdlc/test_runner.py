"""Execute generated tests in a disposable, restricted Linux container."""
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4


def run_tests(files, *, timeout=25, image="python:3.11-slim"):
    name = "sdlc-tests-" + uuid4().hex
    result = {"passed": False, "status": "unavailable", "exit_code": None, "output": ""}

    def docker(*args, seconds=10):
        return subprocess.run(["docker", *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=seconds)

    with tempfile.TemporaryDirectory(prefix="sdlc-tests-") as directory:
        root = Path(directory)
        root.chmod(0o755)
        for path, source in files.items():
            if Path(path).name != path or "/" in path or "\\" in path or not path.endswith(".py"):
                raise ValueError("Invalid test workspace filename")
            target = root / path
            target.write_text(source, encoding="utf-8")
            target.chmod(0o644)
        try:
            started = docker(
                "run", "--detach", "--pull=never", "--name", name, "--network=none",
                "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--user=65534:65534", "--memory=128m", "--memory-swap=128m",
                "--cpus=1", "--pids-limit=32", "--log-driver=local", "--log-opt=max-size=64k",
                "--log-opt=max-file=1", "--log-opt=compress=false", "--tmpfs=/tmp:rw,noexec,nosuid,size=16m",
                "--env=HTTP_PROXY=", "--env=HTTPS_PROXY=", "--env=ALL_PROXY=", "--env=NO_PROXY=",
                "--env=http_proxy=", "--env=https_proxy=", "--env=all_proxy=", "--env=no_proxy=",
                "--mount", f"type=bind,source={root.resolve()},target=/workspace,readonly",
                "--workdir=/workspace", image, "python", "-B", "-E", "-m", "unittest", "discover", "-v",
            )
            if started.returncode:
                result["output"] = started.stderr[-8000:]
                return result
            completion = docker("wait", name, seconds=timeout)
            if completion.returncode:
                result["output"] = completion.stderr[-8000:]
                return result
            code = int(completion.stdout.strip())
            result.update(exit_code=code, status="passed" if code == 0 else "failed", passed=code == 0)
        except subprocess.TimeoutExpired:
            result.update(status="timeout", output=f"Container exceeded its {timeout}s execution limit.\n")
        except (OSError, ValueError) as error:
            result["output"] = str(error)
        finally:
            try:
                logs = docker("logs", "--tail", "150", name, seconds=5)
                if logs.returncode == 0:
                    result["output"] += (logs.stdout + logs.stderr)[-16000:]
            except (OSError, subprocess.TimeoutExpired):
                pass
            finally:
                try:
                    docker("rm", "-f", name, seconds=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
    return result


if __name__ == "__main__":
    bundle = Path(sys.argv[1])
    result = run_tests({path.name: path.read_text(encoding="utf-8") for path in bundle.glob("*.py")
                        if path.is_file() and not path.is_symlink()})
    print(result["output"])
    sys.exit(0 if result["passed"] else 1)
