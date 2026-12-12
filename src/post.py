"""Post a finished video through Zernio (same flow the PC clip bot used).

  python post.py VIDEO.mp4 "caption text" [--only instagram,tiktok] [--dry]

The API key is injected by the cloud environment's network proxy, so no key is
stored here. On another machine set ZERNIO_API_KEY.
"""
import argparse
import json
import mimetypes
import os
import sys
import urllib.request

API = "https://zernio.com/api/v1"
KEY = os.environ.get("ZERNIO_API_KEY", "proxy-injected")


def call(path, body=None, method=None):
    req = urllib.request.Request(
        f"{API}/{path}", method=method or ("POST" if body is not None else "GET"),
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                 "User-Agent": "clipbot/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"{}")


def accounts():
    d = call("accounts")
    return d.get("accounts", d) if isinstance(d, dict) else d


def post(video, text, only=("instagram",), dry=False):
    targets = [a for a in accounts() if a.get("platform") in only and a.get("isActive", True)]
    if not targets:
        sys.exit(f"no connected account for {only}")
    names = ", ".join(f"{a['platform']} @{a.get('username')}" for a in targets)
    if dry:
        print(f"DRY RUN: would post {video} ({os.path.getsize(video) / 1e6:.1f} MB) to {names}\n{text}")
        return None
    ctype = mimetypes.guess_type(video)[0] or "video/mp4"
    pre = call("media/presign", {"filename": os.path.basename(video), "contentType": ctype,
                                 "size": os.path.getsize(video)})
    with open(video, "rb") as fh:
        up = urllib.request.Request(pre["uploadUrl"], data=fh.read(), method="PUT",
                                    headers={"Content-Type": ctype})
        urllib.request.urlopen(up, timeout=600).read()
    body = {"content": text, "mediaItems": [{"type": "video", "url": pre["publicUrl"]}],
            "platforms": [{"platform": a["platform"], "accountId": a["_id"]} for a in targets],
            "publishNow": True}
    if any(a["platform"] == "tiktok" for a in targets):
        body["tiktokSettings"] = {"privacy_level": "PUBLIC_TO_EVERYONE", "allow_comment": True,
                                  "allow_duet": True, "allow_stitch": True}
    res = call("posts", body)
    print(f"posted to {names}: {json.dumps(res)[:400]}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("text")
    ap.add_argument("--only", default="instagram")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    post(a.video, a.text, tuple(a.only.split(",")), a.dry)
