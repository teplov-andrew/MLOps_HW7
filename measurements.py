import csv
import json
import sys
import time
from collections import defaultdict
from math import isfinite, nan
from statistics import mean, median, quantiles
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen

from ollama_server import MODEL

TEXT = ("Continue counting up to 10000, separating every number with a comma. "
        "Include every integer in order.\n" + ", ".join(str(i) for i in range(1, 5000)))


def post(url, body):
    return Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})


def prepare_prompts(url, lengths):
    def call(path, **body):
        with urlopen(post(url + path, body), timeout=60) as reply:
            return json.load(reply)

    tokens = call("/tokenize", content=TEXT, add_special=False)["tokens"]
    return {length: call("/detokenize", tokens=tokens[:length])["content"] for length in set(lengths)}


def measure(url, engine, prompt, length, output, slot, reuse, gate, options):
    if engine == "Ollama":
        request = post(url + "/api/generate", dict(model=MODEL, prompt=prompt, raw=True, stream=True,
                       keep_alive=-1, options={**options, "num_predict": output}))
    else:
        request = post(url + "/completion", dict(prompt=prompt, n_predict=output, temperature=0,
                       seed=42, repeat_penalty=1.0, stream=True, id_slot=slot, cache_prompt=reuse))
    first = last = final = None
    gate.wait(timeout=30)
    start = time.perf_counter()
    with urlopen(request, timeout=600) as response:
        for line in response:
            if engine == "llama-server":
                if not line.startswith(b"data:"):
                    continue
                line = line[5:]
            if not line.strip():
                continue
            now = time.perf_counter()
            event = json.loads(line)
            if "error" in event:
                print(event["error"], file=sys.stderr)
            if event.get("content") or event.get("response") or event.get("thinking"):
                if first is None:
                    first = now
                last = now
            if event.get("done") or event.get("stop"):
                final, end = event, now
                break
    if engine == "Ollama":
        count = final["eval_count"]
        total = final["prompt_eval_count"]
        evaluated = total - final["prompt_eval_cached_count"]
        stop_reason = final.get("done_reason")
    else:
        count = final["tokens_predicted"]
        total = final["tokens_evaluated"]
        evaluated = final["timings"]["prompt_n"]
        stop_reason = final.get("stop_type")
    decode_time = last - first if first is not None else 0
    return dict(slot=slot, start_s=start, end_s=end, target_input=length, target_output=output,
                input_tokens=total, output_tokens=count, prefill_tokens=evaluated, stop_reason=stop_reason,
                ttft_ms=1000*(first-start) if first is not None else float("nan"),
                tpot_ms=1000*decode_time/(count-1) if count > 1 and decode_time else float("nan"),
                decode_tps=(count-1)/decode_time if decode_time and count > 1 else float("nan"),
                latency_s=end-start, output_tps=count/(end-start))


def process_rss(pid):
    pending = {pid}
    seen = set()
    total_kib = 0
    while pending:
        child = pending.pop()
        seen.add(child)
        proc = Path("/proc") / str(child)
        try:
            status = (proc / "status").read_text().splitlines()
            total_kib += next((int(line.split()[1]) for line in status if line.startswith("VmRSS:")), 0)
            for entry in (proc / "task").glob("*/children"):
                pending.update(int(n) for n in entry.read_text().split() if int(n) not in seen)
        except (FileNotFoundError, ProcessLookupError):
            if child == pid:
                return float("nan")
    return total_kib * 1024 * 8 / 1_000_000


def batch(url, engine, pid, prompt, length, output, clients, reuse, options):
    gate = Barrier(clients)
    with ThreadPoolExecutor(clients) as pool:
        futures = [pool.submit(measure, url, engine, prompt, length, output, slot, reuse, gate, options)
                   for slot in range(clients)]
        rows = [future.result() for future in futures]
    elapsed = max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
    rate = sum(r["output_tokens"] for r in rows) / elapsed
    rss = process_rss(pid)
    for row in rows:
        row.update(clients=clients, batch_tps=rate, rss_mbit=rss)
    return rows


METRICS = ("ttft_ms", "tpot_ms", "latency_s", "output_tps", "decode_tps", "rss_mbit", "prefill_tokens")


def summarize(rows):
    first = rows[0]
    result = {k: first[k] for k in ("config", "case", "clients")}
    result["requests"] = len(rows)
    for name in ("input", "output"):
        key = name + "_tokens"
        result["target_" + name] = first.get("target_" + name, first[key])
        result[key] = median(int(r[key]) for r in rows)
    for metric in METRICS:
        values = [float(r[metric]) for r in rows]
        values = [value for value in values if isfinite(value)]
        result[metric + "_mean"] = mean(values) if values else nan
        result[metric + "_median"] = median(values) if values else nan
    latencies = [float(r["latency_s"]) for r in rows]
    result["latency_s_p95"] = (quantiles(latencies, n=100, method="inclusive")[94]
                               if len(latencies) > 1 else latencies[0])
    batches = [float(r["batch_tps"]) for r in rows if int(r["slot"]) == 0]
    result.update(batch_tps_mean=mean(batches), batch_tps_median=median(batches))
    return result


def write_summary(dest):
    groups = defaultdict(list)
    with (dest / "requests.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if "rss_mib" in row:
                row["rss_mbit"] = float(row.pop("rss_mib")) * 2**20 * 8 / 1_000_000
            if row["case"] == "out512":
                row["case"] = "long_output"
            groups[row["config"], row["case"]].append(row)
    summary = [summarize(rows) for rows in groups.values()]
    with (dest / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    write_summary(Path(__file__).resolve().parent / "results")
