import asyncio
import json
import os
import socket
import subprocess
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import urlopen


def server_command(binary, model, kv, settings):
    return [
        binary, "-m", str(model.resolve()), "--host", "127.0.0.1", "--port", str(settings.port),
        "--device", "CUDA0", "-ngl", "99", "-fa", "on", "-ctk", kv, "-ctv", kv,
        "-np", "3", "-c", "12288", "-b", "512", "-ub", "512", "-t", str(settings.threads),
        "--no-kv-unified", "--cache-ram", "0", "--checkpoint-min-step", "512",
    ]


def gpu_uuid(index):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()


def wait_until(probe, timeout):
    async def poll():
        while True:
            try:
                result = probe()
                if result:
                    return result
            except (URLError, TimeoutError):
                pass
            await asyncio.sleep(0.25)

    return asyncio.run(asyncio.wait_for(poll(), timeout))


@contextmanager
def server(command, log_path, gpu, port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port)) 
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
        try:
            def ready():
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                    return json.load(reply)["status"] == "ok"

            wait_until(ready, timeout=240)
            yield proc.pid
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
