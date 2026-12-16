"""
Download every photo in one Wikimedia Commons category (Creative Commons / public
domain), with credits, for a new subject dataset.

  python fetch_commons.py --category "Coca-Cola cans" --out data/coke_raw
  python fetch_commons.py --category "Pepsi cans"     --out data/pepsi_raw

Writes <out>/raw/c_0001.jpg ... and <out>/sources.csv (title, creator, license,
page) for the report. Skips non-photos (svg/pdf/video), images whose short side is
under --min_side, and near-duplicates. Resumable: re-running skips what is there.
Reuses the polite, rate-limit-aware helpers from fetch_bengal_extra.py.
"""
import argparse
import csv
import io
import time
from pathlib import Path

from PIL import Image

from fetch_bengal_extra import COMMONS, dhash, get_bytes, get_json, hamming, strip_html

SKIP_WORDS = ["logo", "drawing", "illustration", "advert", "poster", "sign", "map", "chart"]


def category_files(cat):
    params = {"action": "query", "format": "json", "generator": "categorymembers",
              "gcmtitle": f"Category:{cat}", "gcmtype": "file", "gcmlimit": 50,
              "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1024}
    while True:
        data = get_json(COMMONS, params)
        for page in (data.get("query", {}).get("pages") or {}).values():
            yield page
        if "continue" not in data:
            return
        params.update(data["continue"])
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, help='Commons category without "Category:"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_side", type=int, default=400)
    ap.add_argument("--dup_bits", type=int, default=6)
    a = ap.parse_args()

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cols = ["file", "title", "creator", "license", "license_url", "page_url", "image_url", "width", "height"]
    src = out / "sources.csv"
    rows = list(csv.DictReader(open(src))) if src.exists() else []
    done = {r["page_url"] for r in rows}
    known = [(dhash(Image.open(raw / r["file"])), r["file"]) for r in rows if (raw / r["file"]).exists()]
    n = len(rows)
    skipped = 0

    for page in category_files(a.category):
        info = (page.get("imageinfo") or [{}])[0]
        title = page.get("title", "").replace("File:", "")
        if info.get("descriptionurl") in done:
            continue
        if info.get("mime") not in ("image/jpeg", "image/png", "image/webp") \
                or any(w in title.lower() for w in SKIP_WORDS) \
                or min(info.get("width", 0), info.get("height", 0)) < a.min_side:
            skipped += 1
            continue
        try:
            img = Image.open(io.BytesIO(get_bytes(info.get("thumburl") or info["url"])))
            img = img.convert("RGB")
        except Exception as e:
            print("skip", title, e)
            skipped += 1
            continue
        h = dhash(img)
        if any(hamming(h, k) <= a.dup_bits for k, _ in known):
            skipped += 1
            continue
        n += 1
        fname = f"c_{n:04d}.jpg"
        img.thumbnail((1280, 1280), Image.LANCZOS)
        img.save(raw / fname, quality=92)
        known.append((h, fname))
        meta = info.get("extmetadata", {})
        rows.append({"file": fname, "title": title,
                     "creator": strip_html(meta.get("Artist", {}).get("value", "")),
                     "license": meta.get("LicenseShortName", {}).get("value", ""),
                     "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                     "page_url": info.get("descriptionurl", ""), "image_url": info.get("url", ""),
                     "width": info.get("width"), "height": info.get("height")})
        with open(src, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"[{n}] {fname} <- {title[:70]}", flush=True)
        time.sleep(1.0)
    print(f"\n{n} photos in {raw}; skipped {skipped} this run")


if __name__ == "__main__":
    main()
