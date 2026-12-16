"""
Collect extra Bengal cat photos with open licenses for the LoRA dataset.

Sources (no API key needed):
  - Wikimedia Commons: Bengal-cat categories + keyword search
  - Openverse: index of Creative Commons images (mostly Flickr)

Each kept photo is saved as <out>/raw/bx_0001.jpg, ... and gets a row in
<out>/sources.csv (where it came from, who made it, its license) for the report.

Automatic filters (every skip is logged to <out>/skipped.csv with the reason):
  - title/tags name a lookalike breed, a non-brown coat, a wild cat, a drawing,
    or the Bengal *region* (street cats photographed in West Bengal)
  - image too small (short side < --min_side)
  - near-duplicate of another new photo, OR of any Oxford-IIIT Pet Bengal
    (so the 20 held-out Bengals and the eval reference images stay unseen)

Afterwards YOU flip through raw/ and delete anything that is not one clear
brown/golden Bengal. That manual pass is the curation step for the report.

Usage
  python fetch_bengal_extra.py --out data/bengal_extra --target 250
  python fetch_bengal_extra.py --out data/bengal_extra --dry_run   # only count candidates
"""
import argparse
import csv
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

UA = "DLCV-final-project-dataset/1.0 (student course project; python urllib)"

# Words in a title/tag that mean "not the cat we want". Matched as whole words.
BLOCK = [
    # lookalike or hybrid breeds
    "toyger", "ocicat", "savannah", "serengeti", "egyptian mau", "cheetoh", "pixie",
    "mix", "mixed", "cross", "crossbreed", "hybrid",
    # coats we are not training on (prompt + classifier assume brown/golden)
    "snow", "silver", "charcoal", "melanistic", "blue bengal", "black bengal", "seal",
    # wild animals that share the word "bengal"
    "tiger", "leopard cat", "prionailurus", "bengalensis", "fox", "monitor", "lizard",
    "ocelot", "serval",
    # the place, not the breed (random street cats)
    "west bengal", "kolkata", "calcutta", "bangladesh", "dhaka", "sundarbans",
    # not photos
    "drawing", "illustration", "painting", "cartoon", "sketch", "logo", "toy", "plush",
    "statue", "figurine", "sticker", "meme",
]
BLOCK_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in BLOCK) + r")\b")


# ---------- small helpers ----------
def fetch(url, timeout, read_limit=None, tries=5):
    """GET with backoff: sites answer 429 'Too Many Requests' when we go too fast."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(read_limit) if read_limit else r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or k == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After", 0) or 0) or 5 * 2**k
            if wait > 60:  # server wants a long pause (Wikimedia asks 10 min): give up on this one
                raise
            print(f"  ({e.code}, waiting {wait} s)", flush=True)
            time.sleep(wait)


CACHE = {"path": None, "data": {}}  # search-result pages, saved so a resumed run doesn't re-ask the APIs


def get_json(url, params):
    key = url + "?" + urllib.parse.urlencode(params)
    if key not in CACHE["data"]:
        CACHE["data"][key] = json.loads(fetch(key, 30))
        if CACHE["path"]:
            CACHE["path"].write_text(json.dumps(CACHE["data"]))
    return CACHE["data"][key]


def get_bytes(url, max_mb=25):
    data = fetch(url, 60, max_mb * 2**20 + 1, tries=2)  # throttled photo: skip now, retried on the next run
    if len(data) > max_mb * 2**20:
        raise ValueError("file larger than %d MB" % max_mb)
    return data


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def blocked_word(text):
    """Return the first blocklisted word found in text, or None."""
    m = BLOCK_RE.search(text.lower().replace("_", " "))
    return m.group(1) if m else None


def dhash(img, size=8):
    """64-bit difference hash: robust to resizing/recompression, so it finds
    the same photo even when it was re-uploaded at another size."""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    px = list(g.tobytes())
    bits = 0
    for y in range(size):
        for x in range(size):
            bits = (bits << 1) | (px[y * (size + 1) + x] > px[y * (size + 1) + x + 1])
    return bits


def hamming(a, b):
    return bin(a ^ b).count("1")


# ---------- candidate sources ----------
# Every candidate is a dict with: source, title, text (for filtering), image_url,
# page_url, creator, license, license_url, width, height.

COMMONS = "https://commons.wikimedia.org/w/api.php"
COMMONS_CATS = ["Category:Bengal cats", "Category:Bengal (cat)", "Category:Bengal cat"]


def commons_query(params):
    """Run a Commons generator query, following 'continue' until done."""
    base = {"action": "query", "format": "json", "prop": "imageinfo|categories",
            "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1280, "cllimit": "max"}
    base.update(params)
    while True:
        data = get_json(COMMONS, base)
        for page in (data.get("query", {}).get("pages") or {}).values():
            yield page
        if "continue" not in data:
            return
        base.update(data["continue"])
        time.sleep(1.0)


def commons_subcats(cat):
    try:
        data = get_json(COMMONS, {"action": "query", "format": "json", "list": "categorymembers",
                                  "cmtitle": cat, "cmtype": "subcat", "cmlimit": 100})
        return [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
    except Exception:
        return []


def commons_candidate(page, from_search):
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
        return None
    meta = info.get("extmetadata", {})
    title = page.get("title", "").replace("File:", "")
    cats = " ".join(c["title"].replace("Category:", "") for c in page.get("categories", []))
    if from_search and "bengal" not in title.lower():
        return None  # keyword search is noisy; require "bengal" in the file name
    return {
        "source": "wikimedia_commons",
        "title": title,
        "text": f"{title} {cats}",
        "image_url": info.get("thumburl") or info.get("url"),
        "page_url": info.get("descriptionurl", ""),
        "creator": strip_html(meta.get("Artist", {}).get("value", "")),
        "license": meta.get("LicenseShortName", {}).get("value", ""),
        "license_url": meta.get("LicenseUrl", {}).get("value", ""),
        "width": info.get("width", 0), "height": info.get("height", 0),
    }


def from_commons(log):
    cats = []
    for c in COMMONS_CATS:  # unknown category names just return nothing
        cats += [c] + commons_subcats(c)
    queries = [({"generator": "categorymembers", "gcmtitle": c, "gcmtype": "file", "gcmlimit": 50}, False)
               for c in dict.fromkeys(cats)]
    queries.append(({"generator": "search", "gsrsearch": "bengal cat filetype:bitmap",
                     "gsrnamespace": 6, "gsrlimit": 50}, True))
    for params, is_search in queries:
        try:
            for page in commons_query(params):
                cand = commons_candidate(page, is_search)
                if cand:
                    yield cand
        except Exception as e:
            log(f"commons query failed ({params}): {e}")


OPENVERSE = "https://api.openverse.org/v1/images/"


def from_openverse(log, queries=("bengal cat", "bengal cats", "bengal kitty")):
    for q in queries:
        for page in range(1, 21):  # anonymous API: 20 results/page, about 20 pages max
            try:
                data = get_json(OPENVERSE, {"q": q, "page": page, "page_size": 20, "mature": "false"})
            except Exception as e:
                log(f"openverse '{q}' page {page} stopped: {e}")
                break
            results = data.get("results") or []
            for r in results:
                if r.get("mature") or r.get("source") == "wikimedia":
                    continue  # Wikimedia photos come from the Commons pass (as thumbnails, not originals)
                tags = " ".join(t.get("name", "") for t in (r.get("tags") or []))
                lic = r.get("license", "")
                ver = r.get("license_version") or ""
                yield {
                    "source": "openverse/" + (r.get("source") or r.get("provider") or "?"),
                    "title": r.get("title") or "",
                    "text": f"{r.get('title') or ''} {tags}",
                    "image_url": r.get("url"),
                    "page_url": r.get("foreign_landing_url", ""),
                    "creator": r.get("creator") or "",
                    "license": {"pdm": "Public domain mark", "cc0": "CC0"}.get(lic, f"CC {lic.upper()} {ver}".strip()),
                    "license_url": r.get("license_url", ""),
                    "width": r.get("width") or 0, "height": r.get("height") or 0,
                }
            if page >= (data.get("page_count") or 0) or not results:
                break
            time.sleep(0.3)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bengal_extra")
    ap.add_argument("--pets_root", default="data/oxford-iiit-pet",
                    help="Oxford-IIIT Pet folder; its Bengals are excluded as duplicates")
    ap.add_argument("--target", type=int, default=250,
                    help="stop after this many downloads (collect extra; you will delete some)")
    ap.add_argument("--min_side", type=int, default=400, help="drop images whose short side is smaller")
    ap.add_argument("--dup_bits", type=int, default=6, help="dhash distance that counts as a duplicate")
    ap.add_argument("--no_nc", action="store_true", help="also drop NonCommercial (BY-NC*) licenses")
    ap.add_argument("--sources", nargs="+", default=["commons", "openverse"])
    ap.add_argument("--dry_run", action="store_true", help="list candidates, download nothing")
    a = ap.parse_args()

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    CACHE["path"] = out / "api_cache.json"
    if CACHE["path"].exists():
        CACHE["data"] = json.loads(CACHE["path"].read_text())

    def log(msg):
        print(msg, flush=True)

    # hashes of photos we must not duplicate: all Oxford Bengals + anything already in raw/
    known = []
    for p in sorted(Path(a.pets_root).glob("images/Bengal_*.jpg")):
        known.append((dhash(Image.open(p)), f"oxford:{p.name}"))
    log(f"{len(known)} Oxford Bengals hashed (protects the held-out/eval images)")

    src_csv = out / "sources.csv"
    cols = ["file", "source", "title", "creator", "license", "license_url", "page_url", "image_url",
            "width", "height"]
    rows = list(csv.DictReader(open(src_csv))) if src_csv.exists() else []
    seen_urls = {r["image_url"] for r in rows} | {r["page_url"] for r in rows}
    for r in rows:  # resume: keep earlier downloads that still exist
        f = raw / r["file"]
        if f.exists():
            known.append((dhash(Image.open(f)), r["file"]))
    next_id = 1 + max([int(re.findall(r"\d+", r["file"])[0]) for r in rows] or [0])

    skipped = []
    kept = sum((raw / r["file"]).exists() for r in rows)
    gens = {"commons": from_commons, "openverse": from_openverse}

    for name in a.sources:
        for c in gens[name](log):
            if kept >= a.target:
                break
            key = c["page_url"] or c["image_url"]
            if not c["image_url"] or c["image_url"] in seen_urls or key in seen_urls:
                continue
            seen_urls.update([c["image_url"], key])

            why = None
            word = blocked_word(c["text"])
            if word:
                why = f"blocked word '{word}'"
            elif c["width"] and c["height"] and min(c["width"], c["height"]) < a.min_side:
                why = f"too small ({c['width']}x{c['height']})"
            elif a.no_nc and "NC" in c["license"].upper():
                why = "non-commercial license"
            if why is None and a.dry_run:
                log(f"[candidate] {c['source']}: {c['title'][:70]}")
                kept += 1
                continue
            if why is None:
                try:
                    img = Image.open(io.BytesIO(get_bytes(c["image_url"])))
                    img.load()
                    img = img.convert("RGB")
                except Exception as e:
                    why = f"download failed: {e}"
            if why is None and min(img.size) < a.min_side:
                why = f"too small ({img.size[0]}x{img.size[1]})"
            if why is None:
                h = dhash(img)
                dup = next((n for k, n in known if hamming(h, k) <= a.dup_bits), None)
                if dup:
                    why = f"duplicate of {dup}"
            if why:
                skipped.append({"title": c["title"], "page_url": c["page_url"], "reason": why})
                continue

            img.thumbnail((1280, 1280), Image.LANCZOS)  # cap size; training crops to 480 anyway
            fname = f"bx_{next_id:04d}.jpg"
            img.save(raw / fname, quality=92)
            known.append((h, fname))
            rows.append({"file": fname, **{k: c[k] for k in cols if k != "file"}})
            next_id += 1
            kept += 1
            log(f"[{kept}/{a.target}] {fname} <- {c['source']}: {c['title'][:60]}")
            time.sleep(1.0)  # image hosts (Flickr) rate-limit bursts
            if True:  # save progress after every photo so a crash or Ctrl-C loses nothing
                write_csv(src_csv, cols, rows)

    if not a.dry_run:
        write_csv(src_csv, cols, rows)
    write_csv(out / "skipped.csv", ["title", "page_url", "reason"], skipped)
    log(f"\n{'candidates' if a.dry_run else 'photos in raw/'}: {kept}   skipped: {len(skipped)} "
        f"(reasons in {out/'skipped.csv'})")
    if not a.dry_run:
        log(f"Next: open {raw} in Finder (gallery view), delete every photo that is not ONE clear "
            f"brown/golden Bengal, then run make_dataset.py extra.")


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
