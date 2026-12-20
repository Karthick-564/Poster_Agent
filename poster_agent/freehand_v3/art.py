"""Explicit, separate ComfyUI stage. Only an artwork prompt reaches the server."""
import argparse
import io
import json
from pathlib import Path

from PIL import Image

from poster_agent.assets.comfy import ComfyClient
from poster_agent.assets.workflows import flux_workflow


def generate(prompt: str, seed: int, height: int, server: str, out: Path):
    if out.exists():
        raise FileExistsError(out)
    client = ComfyClient(server)
    graph, node = flux_workflow(prompt, 1024, round(height * 1024 / 1080), seed)
    graph[node] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".job.json")
    if log.exists():
        saved = json.loads(log.read_bytes())
        if saved["workflow"] != graph or saved["server"] != server:
            raise ValueError("Use a fresh output name for new artwork")
        job = saved["job"]
    else:
        job = client.queue(graph)
        log.write_text(json.dumps(dict(job=job, workflow=graph, server=server), indent=2))
    meta = client.wait(job)["outputs"][node]["images"][0]
    response = client.http.get(client.base + "/view", params={**meta, "preview": "jpeg;97"})
    response.raise_for_status()
    Image.open(io.BytesIO(response.content)).save(out, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", required=True)
    args = parser.parse_args()
    generate(**json.loads(args.spec.read_bytes()), server=args.server, out=args.output)
