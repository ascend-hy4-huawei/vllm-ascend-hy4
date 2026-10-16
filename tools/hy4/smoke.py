# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import argparse
import base64
import json
import mimetypes
import time
import urllib.request
from pathlib import Path


def media_part(path: Path, modality: str) -> dict:
    mime = mimetypes.guess_type(path.name)[0] or ("image/png" if modality == "image" else "video/mp4")
    encoded = base64.b64encode(path.read_bytes()).decode()
    return {"type": f"{modality}_url", f"{modality}_url": {"url": f"data:{mime};base64,{encoded}"}}


def main():
    parser = argparse.ArgumentParser(description="Verify HY4 OpenAI text/image/video requests.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="hy4")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{args.url}/v1/models", timeout=30) as response:
        assert response.status == 200
        models = json.load(response)
    assert args.model in [entry["id"] for entry in models["data"]]
    cases = [("text", [{"type": "text", "text": "你好，请简短介绍自己。"}])]
    if args.image:
        image = media_part(args.image, "image")
        cases.extend(
            [
                ("image", [image, {"type": "text", "text": "描述图片。"}]),
                ("two-images", [image, {"type": "text", "text": "比较两张图片。"}, image]),
            ]
        )
    if args.video:
        cases.append(("video", [media_part(args.video, "video"), {"type": "text", "text": "描述视频。"}]))
    results = {"models": models, "requests": []}
    for name, content in cases:
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"reasoning_effort": "no_think"},
        }
        request = urllib.request.Request(
            f"{args.url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        with opener.open(request, timeout=args.timeout) as response:
            body = json.load(response)
            assert response.status == 200
        message = body["choices"][0]["message"]
        assert message.get("content") or message.get("reasoning"), body
        results["requests"].append(
            {"case": name, "status": 200, "latency_s": time.perf_counter() - start, "response": body}
        )
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"{name}: HTTP 200, non-empty output", flush=True)


if __name__ == "__main__":
    main()
