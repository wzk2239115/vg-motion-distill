#!/usr/bin/env python3
"""Submit one MiniMax-H3 clip through the 360 video API and save the mp4."""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_BASE = "https://api.360.cn"
MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
DONE = {"success", "succeeded"}
FAILED = {"fail", "failed", "error", "cancelled", "canceled"}


def image_ref(value):
    if value.startswith(("http://", "https://", "data:")):
        return value
    if not os.path.isfile(value):
        raise SystemExit(f"找不到图片 {value}。不传 --first-frame 就是纯文字生成。")
    ext = os.path.splitext(value)[1].lower()
    with open(value, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return f"data:{MIME.get(ext, 'image/png')};base64,{encoded}"


def opener(use_proxy):
    if use_proxy:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(method, url, key, payload=None, use_proxy=False):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with opener(use_proxy).open(req, timeout=120) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:2000]
        raise SystemExit(f"HTTP {exc.code}: {detail}")


def download(url, path, use_proxy=False):
    with opener(use_proxy).open(url, timeout=120) as resp, open(path, "wb") as handle:
        handle.write(resp.read())


def main():
    parser = argparse.ArgumentParser(description="Generate one clip via 360 MiniMax-H3")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--first-frame", help="local image or http(s) url")
    parser.add_argument("--last-frame", help="local image or http(s) url")
    parser.add_argument("--out", default="out/clip.mp4")
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--resolution", default="2K")
    parser.add_argument("--model", default="minimax/MiniMax-H3")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--use-proxy", action="store_true", help="use http_proxy/https_proxy")
    args = parser.parse_args()

    key = os.environ.get("API_360_KEY", "").strip()
    if not key:
        raise SystemExit("set API_360_KEY to the key in your OpenCode 360 provider")
    base = os.environ.get("API_360_BASE_URL", DEFAULT_BASE).rstrip("/")

    prompt = args.prompt
    if not any(word in prompt.lower() for word in ("camera", "镜头", "机位")):
        prompt = prompt.rstrip() + " The camera stays fixed."

    content = [{"type": "text", "text": prompt}]
    if args.first_frame:
        content.append({"type": "image_url", "image_url": {"url": image_ref(args.first_frame)}})
    if args.last_frame:
        content.append({"type": "image_url", "image_url": {"url": image_ref(args.last_frame)}})

    payload = {
        "model": args.model,
        "content": content,
        "duration": args.duration,
        "extra_body": {
            "resolution": args.resolution,
            "duration": args.duration,
            "ratio": "adaptive" if args.first_frame else "16:9",
        },
    }
    created = call("POST", f"{base}/v1/videos/async_generations", key, payload, args.use_proxy)
    data = created.get("data") or {}
    task_id = data.get("id")
    if not task_id:
        raise SystemExit(f"no task id: {json.dumps(created)[:2000]}")
    print(f"task_id {task_id}", flush=True)

    query = f"{base}/v1/videos/async_generations/{urllib.parse.quote(task_id, safe='')}"
    deadline = time.time() + args.timeout
    video_url = None
    while time.time() < deadline:
        time.sleep(10)
        body = call("GET", query, key, use_proxy=args.use_proxy)
        item = body.get("data") or {}
        status = str(item.get("status", "")).lower()
        reason = item.get("failure_reason") or ""
        print(f"status {status}", flush=True)
        if reason or status in FAILED:
            raise SystemExit(f"generation {status}: {reason or json.dumps(item)[:2000]}")
        if status in DONE or item.get("url"):
            video_url = item.get("url")
            break
    if not video_url:
        raise SystemExit(f"timed out waiting for {task_id}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    download(video_url, args.out, args.use_proxy)
    print(args.out, flush=True)


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
