#!/usr/bin/env python3
"""Submit one MiniMax-H3 clip and save the mp4. This step does not use a GPU."""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

DEFAULT_BASE = "https://api.minimax.io"
MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def image_ref(value):
    if value.startswith(("http://", "https://", "data:")):
        return value
    ext = os.path.splitext(value)[1].lower()
    with open(value, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return f"data:{MIME.get(ext, 'image/png')};base64,{encoded}"


def call(method, url, key, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:2000]
        raise SystemExit(f"HTTP {exc.code}: {detail}")


def task_of(body):
    if isinstance(body.get("task"), dict):
        return body["task"]
    return body


def task_id_of(body):
    task = task_of(body)
    for key in ("task_id", "id"):
        if body.get(key):
            return body[key]
        if task.get(key):
            return task[key]
    raise SystemExit(f"no task_id in response: {json.dumps(body)[:2000]}")


def build_content(prompt, first, last):
    content = [{"type": "text", "text": prompt}]
    if first:
        content.append(
            {
                "type": "image_url",
                "role": "first_frame",
                "image_url": {"url": image_ref(first)},
            }
        )
    if last:
        content.append(
            {
                "type": "image_url",
                "role": "last_frame",
                "image_url": {"url": image_ref(last)},
            }
        )
    return content


def main():
    parser = argparse.ArgumentParser(description="Generate one MiniMax-H3 clip")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--first-frame", help="local image or http(s) url")
    parser.add_argument("--last-frame", help="local image or http(s) url")
    parser.add_argument("--out", default="out/clip.mp4")
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--resolution", default="768P", choices=("480P", "768P", "2K"))
    parser.add_argument("--model", default="MiniMax-H3")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if not key:
        raise SystemExit("set MINIMAX_API_KEY")
    base = os.environ.get("MINIMAX_BASE_URL", DEFAULT_BASE).rstrip("/")

    prompt = args.prompt
    if "camera" not in prompt.lower():
        prompt = prompt.rstrip() + " The camera stays fixed."

    payload = {
        "model": args.model,
        "content": build_content(prompt, args.first_frame, args.last_frame),
        "duration": args.duration,
        "resolution": args.resolution,
        "generate_audio": False,
    }
    if not args.first_frame:
        payload["ratio"] = "16:9"

    created = call("POST", f"{base}/v2/video_generation", key, payload)
    task_id = task_id_of(created)
    print(f"task_id {task_id}", flush=True)

    deadline = time.time() + args.timeout
    video_url = None
    while time.time() < deadline:
        time.sleep(10)
        body = call("GET", f"{base}/v2/query/video_generation/{task_id}", key)
        task = task_of(body)
        status = str(task.get("status", "")).lower()
        print(f"status {status}", flush=True)
        if status in ("succeeded", "success"):
            video_url = (task.get("content") or {}).get("url")
            break
        if status in ("failed", "fail", "cancelled", "canceled"):
            raise SystemExit(f"generation {status}: {json.dumps(task)[:2000]}")
    if not video_url:
        raise SystemExit(f"timed out waiting for {task_id}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    urllib.request.urlretrieve(video_url, args.out)
    print(args.out, flush=True)


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
