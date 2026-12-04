import json
import os
import signal
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from llama_server import wait_until

MODEL = "hw7-qwen35:latest"


def api(url, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    request = Request(url + path, data, {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def reset_runner(url, options):
    api(url, "/api/generate", dict(model=MODEL, keep_alive=0, stream=False))
    wait_until(lambda: not api(url, "/api/ps", timeout=2)["models"], timeout=120)
    api(url, "/api/generate", dict(model=MODEL, keep_alive=-1, stream=False, options=options))


@contextmanager
def ollama_server(binary, model, gpu, port, dest):
    url = f"http://127.0.0.1:{port}"
    store = Path(__file__).resolve().parent / "models" / "ollama-store"
    settings = dict(OLLAMA_HOST=url, OLLAMA_MODELS=str(store), OLLAMA_NUM_PARALLEL="3",
                    OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="f16",
                    OLLAMA_NO_CLOUD="1", CUDA_VISIBLE_DEVICES=gpu)
    env = {**os.environ, **settings}
    source = f'FROM "{model.resolve()}"'
    create = [binary, "create", MODEL, "-f", "/dev/stdin"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    with (dest / "ollama.log").open("w") as log:
        proc = subprocess.Popen([binary, "serve"], env=env, stdout=log, stderr=log,
                                start_new_session=True)
        try:
            wait_until(lambda: api(url, "/api/version", timeout=2)["version"], timeout=60)
            subprocess.run(create, input=source + "\n", text=True, env=env, check=True, stdout=log, stderr=log)
            yield proc.pid
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
