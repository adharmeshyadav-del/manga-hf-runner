import base64
import os, sys, json, time, tempfile, shutil, urllib.request
import threading
from concurrent.futures import ThreadPoolExecutor
from curl_cffi import requests as c_requests
from huggingface_hub import HfApi

BASE_URL = "https://atsu.moe"
CDN_URL = "https://cdn.atsu.moe"
HF_TOKEN = os.environ["HF_TOKEN"]
HF_BUCKET = os.environ.get("HF_BUCKET", "BP0909/MANGA-AI")
ATSU_IDS = [x.strip() for x in os.environ.get("ATSU_IDS", "").split(",") if x.strip()]
MAX_CHAPTERS = int(os.environ.get("MAX_CHAPTERS", "0") or "0")
CB_URL = os.environ.get("HF_CALLBACK_URL", "")
CB_SECRET = os.environ.get("HF_CALLBACK_SECRET", "")
VPS_BASE = CB_URL.split("/api/hf/")[0] if "/api/hf/" in CB_URL else ""

api = HfApi(token=HF_TOKEN)

def post_cb(payload):
    if not CB_URL:
        return
    for attempt in range(3):
        try:
            req = urllib.request.Request(CB_URL, data=json.dumps(payload).encode(), method="POST", headers={
                "Content-Type": "application/json",
                "x-hf-secret": CB_SECRET,
                "User-Agent": "hf-manga-worker"
            })
            urllib.request.urlopen(req, timeout=30).read()
            return
        except Exception as e:
            print(f"[CB Warn attempt {attempt+1}] {e}")
            time.sleep(2 * (attempt + 1))

def fetch_manifest(atsu_id):
    if not VPS_BASE:
        return None
    try:
        req = urllib.request.Request(f"{VPS_BASE}/api/hf/manifest/{atsu_id}", headers={
            "x-hf-secret": CB_SECRET,
            "User-Agent": "hf-manga-worker"
        })
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None

def delete_manifest(atsu_id):
    if not VPS_BASE:
        return
    try:
        req = urllib.request.Request(f"{VPS_BASE}/api/hf/manifest/{atsu_id}", method="DELETE", headers={
            "x-hf-secret": CB_SECRET,
            "User-Agent": "hf-manga-worker"
        })
        urllib.request.urlopen(req, timeout=15).read()
    except Exception:
        pass

def get_json(sess, url):
    for attempt in range(3):
        r = sess.get(url, timeout=25)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (403, 429, 502, 503):
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed GET {url}: HTTP {r.status_code}")

_tls = threading.local()
def get_thread_sess():
    if not hasattr(_tls, "sess"):
        _tls.sess = c_requests.Session(impersonate="chrome")
    return _tls.sess

def download_file(url, dest):
    sess = get_thread_sess()
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=25)
            if r.status_code == 200 and len(r.content) > 200:
                with open(dest, "wb") as f:
                    f.write(r.content)
                return len(r.content)
        except Exception:
            pass
        time.sleep(1 + attempt)
    raise RuntimeError(f"Download failed: {url}")

def norm_poster(img):
    if not img: return None
    if img.startswith("http"): return img
    if img.startswith("/static/"): return f"{CDN_URL}{img}"
    if img.startswith("posters/"): return f"{CDN_URL}/static/{img}"
    return f"{CDN_URL}/static/{img.lstrip("/")}"

def get_existing_chapters(atsu_id):
    done = set()
    try:
        items = api.list_bucket_tree(HF_BUCKET, prefix=f"manga/{atsu_id}/", recursive=True)
        for it in items:
            p = getattr(it, "path", "") or ""
            if p.endswith("/manifest.json"):
                parts = p.split("/")
                if len(parts) >= 4 and parts[2].startswith("ch_"):
                    done.add(parts[2][3:])
    except Exception:
        pass
    return done

def sync_manga(atsu_id):
    sess = c_requests.Session(impersonate="chrome")
    manifest = fetch_manifest(atsu_id)
    if manifest and manifest.get("mangaPage"):
        m = manifest["mangaPage"]
        raw_chs = manifest.get("chapters") or []
        chapter_pages_map = manifest.get("chapterPages") or {}
        print(f"[{atsu_id}] Using pre-fetched VPS manifest ({len(raw_chs)} chapters)")
    else:
        page_data = get_json(sess, f"{BASE_URL}/api/manga/page?id={atsu_id}")
        m = page_data.get("mangaPage")
        if not m:
            return
        ch_data = get_json(sess, f"{BASE_URL}/api/manga/allChapters?mangaId={atsu_id}")
        raw_chs = ch_data.get("chapters") or []
        chapter_pages_map = {}

    title = m.get("englishTitle") or m.get("title") or atsu_id
    by_num = {}
    for c in raw_chs:
        num = str(c.get("number") if c.get("number") is not None else c.get("index", "0"))
        if num not in by_num or c.get("official"):
            by_num[num] = c
    chapters = sorted(by_num.values(), key=lambda c: float(c.get("number") or c.get("index") or 0))
    if MAX_CHAPTERS > 0:
        chapters = chapters[:MAX_CHAPTERS]

    existing = get_existing_chapters(atsu_id)
    pending = [c for c in chapters if str(c.get("number") if c.get("number") is not None else c.get("index", "0")) not in existing]
    print(f"[{atsu_id}] {title} | total={len(chapters)} existing={len(existing)} pending={len(pending)}")

    work_dir = tempfile.mkdtemp(prefix=f"hf_{atsu_id}_")
    try:
        cover_url = norm_poster((m.get("poster") or {}).get("image") or (m.get("poster") or {}).get("largeImage"))
        banner_url = norm_poster((m.get("banner") or {}).get("url"))
        cover_hf = None
        banner_hf = None
        batch_files = []

        if manifest and manifest.get("coverB64"):
            cp = os.path.join(work_dir, "cover.jpg")
            with open(cp, "wb") as f:
                f.write(base64.b64decode(manifest["coverB64"]))
            cover_hf = f"manga/{atsu_id}/cover.jpg"
            batch_files.append((cp, cover_hf))
        elif cover_url:
            try:
                cp = os.path.join(work_dir, "cover.jpg")
                download_file(cover_url, cp)
                cover_hf = f"manga/{atsu_id}/cover.jpg"
                batch_files.append((cp, cover_hf))
            except Exception:
                pass

        if manifest and manifest.get("bannerB64"):
            bp = os.path.join(work_dir, "banner.jpg")
            with open(bp, "wb") as f:
                f.write(base64.b64decode(manifest["bannerB64"]))
            banner_hf = f"manga/{atsu_id}/banner.jpg"
            batch_files.append((bp, banner_hf))
        elif banner_url:
            try:
                bp = os.path.join(work_dir, "banner.jpg")
                download_file(banner_url, bp)
                banner_hf = f"manga/{atsu_id}/banner.jpg"
                batch_files.append((bp, banner_hf))
            except Exception:
                pass

        manga_payload = {
            "atsuId": atsu_id,
            "title": title,
            "titleOriginal": m.get("title"),
            "englishTitle": m.get("englishTitle"),
            "otherNames": m.get("otherNames") or [],
            "description": m.get("synopsis") or "",
            "coverOriginal": cover_url,
            "coverHf": cover_hf,
            "bannerOriginal": banner_url,
            "bannerHf": banner_hf,
            "genres": [g.get("name") for g in (m.get("genres") or []) if g.get("name")],
            "tags": [{"name": t.get("name"), "path": t.get("namePath"), "weight": t.get("weight")} for t in (m.get("tags") or [])],
            "authors": [{"name": a.get("name"), "slug": a.get("slug"), "type": a.get("type")} for a in (m.get("authors") or [])],
            "scanlators": [{"id": s.get("id"), "name": s.get("name")} for s in (m.get("scanlators") or [])],
            "status": m.get("status") or "Ongoing",
            "type": str(m.get("type") or "Manga").title(),
            "format": str(m.get("type") or "MANGA").upper(),
            "medium": m.get("medium") or "Comic",
            "released": m.get("released"),
            "isAdult": bool(m.get("isAdult")),
            "views": m.get("views"),
            "avgRating": m.get("avgRating"),
            "totalChapters": m.get("distinctChapterCount") or m.get("totalChapterCount") or len(chapters),
            "hasVolumes": bool(m.get("hasVolumes")),
            "externalIds": {"anilistId": m.get("anilistId"), "malId": m.get("malId")}
        }
        if batch_files:
            api.batch_bucket_files(bucket_id=HF_BUCKET, add=batch_files)
            batch_files = []
        post_cb({"manga": manga_payload})

        if not pending:
            if manifest:
                delete_manifest(atsu_id)
            return

        meta_path = os.path.join(work_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False)
        batch_files.append((meta_path, f"manga/{atsu_id}/metadata.json"))

        pending_cb = []
        for idx, ch in enumerate(pending):
            ch_id = ch["id"]
            num = str(ch.get("number") if ch.get("number") is not None else ch.get("index", "0"))
            if ch_id in chapter_pages_map and chapter_pages_map[ch_id]:
                page_imgs = chapter_pages_map[ch_id]
            else:
                rd = get_json(sess, f"{BASE_URL}/api/read/chapter?mangaId={atsu_id}&chapterId={ch_id}")
                page_imgs = [str(p.get("image") or "") for p in (rd.get("readChapter", {}).get("pages") or []) if p.get("image")]

            if not page_imgs:
                continue

            ch_dir = os.path.join(work_dir, f"ch_{num}")
            os.makedirs(ch_dir, exist_ok=True)
            tasks = []
            remote_pages = []
            with ThreadPoolExecutor(max_workers=24) as ex:
                for p_idx, img_path in enumerate(page_imgs, 1):
                    full_url = img_path if img_path.startswith("http") else f"{CDN_URL}{"" if img_path.startswith("/") else "/"}{img_path}"
                    ext = os.path.splitext(full_url.split("?")[0])[1] or ".avif"
                    fname = f"page_{p_idx:03d}{ext}"
                    local_p = os.path.join(ch_dir, fname)
                    remote_p = f"manga/{atsu_id}/ch_{num}/{fname}"
                    tasks.append((ex.submit(download_file, full_url, local_p), local_p, remote_p))
                for fut, local_p, remote_p in tasks:
                    fut.result()
                    batch_files.append((local_p, remote_p))
                    remote_pages.append(remote_p)

            man_path = os.path.join(ch_dir, "manifest.json")
            with open(man_path, "w", encoding="utf-8") as f:
                json.dump({"atsuId": atsu_id, "chapterId": ch_id, "chapterNum": num, "pages": remote_pages}, f)
            batch_files.append((man_path, f"manga/{atsu_id}/ch_{num}/manifest.json"))
            pending_cb.append({"chapterId": ch_id, "chapterNum": num, "totalPages": len(remote_pages), "hfBucket": HF_BUCKET, "pages": remote_pages})

            if len(batch_files) >= 300 or idx == len(pending) - 1:
                for c_try in range(3):
                    try:
                        api.batch_bucket_files(bucket_id=HF_BUCKET, add=batch_files)
                        break
                    except Exception as ce:
                        if c_try == 2: raise
                        print(f"  [HF Retry {c_try+1}] {ce}")
                        time.sleep(3 * (c_try + 1))
                for cb_ch in pending_cb:
                    post_cb({"atsuId": atsu_id, "chapter": cb_ch})
                print(f"  [Committed+DB] {title} ({len(pending_cb)} ch)")
                batch_files = []
                pending_cb = []
        if manifest:
            delete_manifest(atsu_id)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    for aid in ATSU_IDS:
        try:
            sync_manga(aid)
        except Exception as e:
            print(f"[Error] {aid}: {e}", file=sys.stderr)
