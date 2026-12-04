import csv
import json
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

import hydra
from omegaconf import DictConfig

from llama_server import gpu_uuid, server, server_command
from measurements import batch, prepare_prompts, post, write_summary
from ollama_server import MODEL, ollama_server, reset_runner

ROOT = Path(__file__).resolve().parent


def configurations(models):
    q4 = Path(models.q4)
    configs = [("llama-server", "Q4_K_M", q4), ("Ollama", "Q4_K_M", q4)]
    if models.q8 is not None:
        configs.append(("llama-server", "Q8_0", Path(models.q8)))
    return configs


def experiment_grid(tokens):
    return [
        ("base", tokens.short_input, tokens.short_output, 1),
        ("long", tokens.long_input, tokens.short_output, 1),
        ("long_output", tokens.short_input, tokens.long_output, 1),
        ("parallel2", tokens.short_input, tokens.short_output, 2),
        ("parallel3", tokens.short_input, tokens.short_output, 3),
    ]


@contextmanager
def start_engine(engine, binary, model, gpu, cfg, dest):
    if engine == "Ollama":
        port = cfg.ollama.port
        with ollama_server(binary, model, gpu, port, dest) as pid:
            yield f"http://127.0.0.1:{port}", pid
    else:
        port = cfg.server.port
        command = server_command(binary, model, "f16", cfg.server)
        log = dest / f"{model.stem}.log"
        with server(command, log, gpu, port) as pid:
            yield f"http://127.0.0.1:{port}", pid


def warmup(url, engine, options):
    text = "Winter in the mountains"
    if engine == "Ollama":
        reset_runner(url, options)
        request = post(url + "/api/generate", dict(model=MODEL, prompt=text, raw=True, stream=False,
                       keep_alive=-1, options={**options, "num_predict": 1}))
    else:
        request = post(url + "/completion", dict(prompt=text, n_predict=1, temperature=0,
                       id_slot=0, cache_prompt=False))
    with urlopen(request, timeout=600) as reply:
        json.load(reply)


def collect(url, pid, engine, prompts, cases, repeats, options):
    for case, length, output, clients in cases:
        print(engine, case, flush=True)
        passes = [case, "long_2", "long_3"] if case == "long" else [case]
        for repeat in range(1, repeats + 1):
            warmup(url, engine, options)
            for index, name in enumerate(passes):
                rows = batch(url, engine, pid, prompts[length], length, output, clients, index > 0, options)
                for row in rows:
                    yield dict(case=name, repeat=repeat, **row)


@hydra.main(version_base="1.3", config_path=".", config_name="config")
def main(cfg: DictConfig):
    binaries = {"llama-server": cfg.server.binary, "Ollama": cfg.ollama.binary}
    cases = experiment_grid(cfg.tokens)
    configs = configurations(cfg.models)
    gpu = gpu_uuid(cfg.gpu)
    options = dict(num_ctx=4096, num_batch=512, num_gpu=99, num_thread=cfg.server.threads,
                   seed=42, temperature=0, repeat_penalty=1.0)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    prompts = {}
    with (dest / "requests.csv").open("w", newline="") as raw:
        writer = None
        for engine, quant, model in configs:
            config = f"{engine}/{quant}"
            with start_engine(engine, binaries[engine], model, gpu, cfg, dest) as (url, pid):
                if not prompts:
                    prompts = prepare_prompts(url, [length for _, length, _, _ in cases])
                for metrics in collect(url, pid, engine, prompts, cases, cfg.repeats, options):
                    row = dict(config=config, **metrics)
                    if writer is None:
                        writer = csv.DictWriter(raw, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    raw.flush()
    write_summary(dest)
    print(dest)


if __name__ == "__main__":
    main()
