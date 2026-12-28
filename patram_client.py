#!/usr/bin/env python3
"""Patram 1.5 document-reading layer for AskMyDocs India.

Patram 1.5 is BharatGen's 7B open-weight vision-language model: it reads a
document page as an image (scanned, stamped, handwritten, mixed-language)
and is trained to say it cannot answer instead of guessing.

This client talks to a self-hosted Patram served with vLLM, which exposes
an OpenAI-compatible chat-completions API. BharatGen lists ~24 GB GPU
memory for Patram, so the model is NOT bundled with this repo; point this
client at your served endpoint:

    export PATRAM_BASE_URL=http://localhost:8000/v1
    export PATRAM_MODEL=bharatgenai/Patram1.5-7B   # optional, this is default
    python3 patram_client.py path/to/scan.jpg "What is the due date?"

With no endpoint configured it exits with setup instructions instead of
pretending to have read the document. The grounded Q&A layer in app.py
(chunk -> retrieve -> cite-or-refuse) runs standalone on extracted text,
so the demo works on any laptop; in production Patram's extracted text
feeds that same layer.
"""
import base64, json, mimetypes, os, sys, urllib.request

DEFAULT_MODEL = "bharatgenai/Patram1.5-7B"
SYSTEM = (
    "You read Indian documents (bills, certificates, forms) from page images. "
    "Answer only from what is visible on the page. Quote the exact field you "
    "used. If the answer is not on the page, reply exactly: "
    "Not found in the document. Never guess a number, date, or name."
)

def ask_patram(image_path, question, base_url=None, model=None, timeout=120):
    base_url = (base_url or os.environ.get("PATRAM_BASE_URL", "")).rstrip("/")
    if not base_url:
        raise RuntimeError(
            "PATRAM_BASE_URL is not set. Serve Patram 1.5 with vLLM "
            "(~24 GB GPU) and set PATRAM_BASE_URL to its OpenAI-compatible "
            "endpoint, e.g. http://localhost:8000/v1. "
            "Weights: huggingface.co/bharatgenai/Patram1.5-7B"
        )
    mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    payload = {
        "model": model or os.environ.get("PATRAM_MODEL", DEFAULT_MODEL),
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": question},
            ]},
        ],
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"].strip()

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    try:
        print(ask_patram(sys.argv[1], " ".join(sys.argv[2:])))
    except RuntimeError as e:
        print(e)
        sys.exit(1)
