import os, sys, json, re, time, tempfile, shutil, urllib.request, html as html_mod
import threading
from concurrent.futures import ThreadPoolExecutor
from curl_cffi import requests as c_requests
from huggingface_hub import HfApi

BASE_URL = "https://www.zinmanga.net"
HF_TOKEN = os.environ["HF_TOKEN"]
HF_BUCKET = os.environ.get("HF_BUCKET", "BP0909/MANGA-AI")
SLUGS = [x.strip() for x in os.environ.get("ATSU_IDS", "").split(",") if x.strip()]
MAX_CHAPTERS = int(os.environ.get("MAX_CHAPTERS", "0") or "0")
CB_URL = os.environ.get("HF_CALLBACK_URL", "")
CB_SECRET = os.environ.get("HF_CALLBACK_SECRET", "")

api = HfApi(token=HF_TOKEN)
_tls = threading.local()

def get_sess():
    if not hasattr(_tls, "sess"):
        _tls.sess = c_requests.Session(impersonate="chrome")
    return _tls.sess

def clean_html(s):
    return re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))).strip()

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

def get_text(url, referer=BASE_URL + "/"):
    sess = get_sess()
    last_code = 0
    for attempt in range(3):
        r = sess.get(url, headers={"Referer": referer}, timeout=25)
        if r.status_code == 200:
            return r.text
        last_code = r.status_code
        if r.status_code in (403, 429, 502, 503):
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed GET {url}: HTTP {last_code}")

def download_file(url, dest):
    sess = get_sess()
    for attempt in range(3):
        try:
            r = sess.get(url, headers={"Referer": BASE_URL + "/"}, timeout=25)
            if r.status_code == 200 and len(r.content) > 50:
                with open(dest, "wb") as f:
                    f.write(r.content)
                return len(r.content)
        except Exception:
            pass
        time.sleep(1 + attempt)
    raise RuntimeError(f"Download failed: {url}")

def get_existing_chapters(slug):
    done = set()
    try:
        items = api.list_bucket_tree(HF_BUCKET, prefix=f"manga/{slug}/", recursive=True)
        for it in items:
            p = getattr(it, "path", "") or ""
            if p.endswith("/manifest.json"):
                parts = p.split("/")
                if len(parts) >= 4 and parts[2].startswith("ch_"):
                    done.add(parts[2][3:])
    except Exception:
        pass
    return done

def parse_zin_details(slug):
    html = get_text(f"{BASE_URL}/manga/{slug}")
    tm = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S | re.I)
    title = clean_html(tm.group(1)) if tm else slug

    og = re.search(r'property="og:image"\s+content="(https?://[^"]+)"', html, re.I) or re.search(r'content="(https?://[^"]+)"\s+property="og:image"', html, re.I)
    sbox = re.search(r'<div class="summary_image">([\s\S]*?)</div>', html, re.I)
    simg = re.search(r'<img[^>]+(?:data-src|src)="(https?://[^"]+)"', sbox.group(1), re.I) if sbox else None
    raw_cov = (simg.group(1) if simg else None) or (og.group(1) if og else None)
    cover = raw_cov if raw_cov and "/cdn-cgi/" not in raw_cov and not raw_cov.endswith(".js") else None

    dm = re.search(r'<div class="summary__content[^"]*">([\s\S]*?)</div>', html, re.I)
    desc = clean_html(dm.group(1)) if dm else ""

    genres = []
    gm = re.search(r'<div class="genres-content">([\s\S]*?)</div>', html, re.I)
    if gm:
        genres = [clean_html(x) for x in re.findall(r"<a[^>]*>([\s\S]*?)</a>", gm.group(1), re.I) if clean_html(x)]

    authors = []
    am = re.search(r'<div class="author-content">([\s\S]*?)</div>', html, re.I)
    if am:
        authors = [{"name": clean_html(x), "type": "Author"} for x in re.findall(r"<a[^>]*>([\s\S]*?)</a>", am.group(1), re.I) if clean_html(x)]

    other_names = []
    status = "Ongoing"
    views = None
    for block in re.findall(r'<div class="post-content_item">([\s\S]*?)</div>\s*</div>', html, re.I):
        hm = re.search(r"<h5[^>]*>([\s\S]*?)</h5>", block, re.I)
        vm = re.search(r'<div class="summary-content">([\s\S]*?)</div>', block, re.I)
        k = clean_html(hm.group(1)).lower() if hm else ""
        v = clean_html(vm.group(1)) if vm else ""
        if not v: continue
        if "alternative" in k:
            other_names = [x.strip() for x in re.split(r"[;,]", v) if x.strip()]
        elif "status" in k:
            status = v
        elif "view" in k:
            try: views = int(v.replace(",", ""))
            except Exception: pass

    lg = [g.lower() for g in genres]
    mtype = "Manhwa" if "manhwa" in lg else ("Manhua" if "manhua" in lg else "Manga")
    return {
        "title": title, "cover": cover, "description": desc,
        "genres": genres or ["Manga"], "authors": authors,
        "otherNames": other_names, "status": status, "views": views,
        "type": mtype, "isAdult": any(x in lg for x in ("adult", "mature", "smut"))
    }

def get_zin_chapters(slug):
    all_chs = []
    page = 1
    last_page = 1
    while page <= last_page and page <= 50:
        data = json.loads(get_text(f"{BASE_URL}/api/comics/{slug}/chapters?per_page=100&page={page}"))
        d = data.get("data") or {}
        all_chs.extend(d.get("chapters") or [])
        last_page = int(d.get("last_page") or 1)
        page += 1
    by_num = {}
    for c in all_chs:
        num = str(c.get("chapter_num") if c.get("chapter_num") is not None else "0")
        if num not in by_num:
            c_slug = c.get("chapter_slug") or f"chapter-{num}"
            by_num[num] = {"id": str(c.get("chapter_id") or c_slug), "num": num, "link": f"{BASE_URL}/manga/{slug}/{c_slug}"}
    def sort_key(x):
        try: return float(x["num"])
        except Exception: return 0.0
    return sorted(by_num.values(), key=sort_key)

def sync_manga(slug):
    m = parse_zin_details(slug)
    chapters = get_zin_chapters(slug)
    if MAX_CHAPTERS > 0:
        chapters = chapters[:MAX_CHAPTERS]

    existing = get_existing_chapters(slug)
    pending = [c for c in chapters if c["num"] not in existing]
    print(f"[{slug}] {m['title']} | total={len(chapters)} existing={len(existing)} pending={len(pending)}")

    work_dir = tempfile.mkdtemp(prefix=f"hf_{slug}_")
    try:
        cover_hf = None
        batch_files = []
        if m["cover"]:
            try:
                ext = os.path.splitext(m["cover"].split("?")[0])[1] or ".jpg"
                cp = os.path.join(work_dir, f"cover{ext}")
                download_file(m["cover"], cp)
                cover_hf = f"manga/{slug}/cover{ext}"
                batch_files.append((cp, cover_hf))
            except Exception:
                pass

        manga_payload = {
            "atsuId": slug,
            "title": m["title"],
            "titleOriginal": m["title"],
            "englishTitle": m["title"],
            "otherNames": m["otherNames"],
            "description": m["description"],
            "coverOriginal": m["cover"],
            "coverHf": cover_hf,
            "bannerOriginal": None,
            "bannerHf": None,
            "genres": m["genres"],
            "tags": [],
            "authors": m["authors"],
            "scanlators": [],
            "status": m["status"],
            "type": m["type"],
            "format": m["type"].upper(),
            "medium": "Comic",
            "released": None,
            "isAdult": m["isAdult"],
            "views": m["views"],
            "avgRating": None,
            "totalChapters": len(chapters),
            "hasVolumes": False,
            "externalIds": {"zinSlug": slug}
        }
        if batch_files:
            api.batch_bucket_files(bucket_id=HF_BUCKET, add=batch_files)
            batch_files = []
        post_cb({"manga": manga_payload})

        if not pending:
            return

        pending_cb = []
        for idx, ch in enumerate(pending):
            ch_html = get_text(ch["link"])
            raw_imgs = re.findall(r'(?:data-src|src)=["\'](https?://[^"\'\s<>]+\.(?:jpg|jpeg|png|webp|avif)(?:\?[^"\'\s<>]*)?)["\']', ch_html, re.I)
            seen = set()
            page_urls = []
            for u in raw_imgs:
                u = re.sub(r'([^:])//+', r'\1/', u)
                lu = u.lower()
                if any(k in lu for k in ("cdn.zinmanga", "2xstorage", "/zin/", "/chapter")) and not any(b in lu for b in ("thumb", "icon", "logo", "avatar", "cropped-img")):
                    if u not in seen:
                        seen.add(u)
                        page_urls.append(u)
            if not page_urls:
                continue

            num = ch["num"]
            ch_dir = os.path.join(work_dir, f"ch_{num}")
            os.makedirs(ch_dir, exist_ok=True)
            tasks = []
            remote_pages = []
            with ThreadPoolExecutor(max_workers=24) as ex:
                for p_idx, full_url in enumerate(page_urls, 1):
                    ext = os.path.splitext(full_url.split("?")[0])[1] or ".jpg"
                    fname = f"page_{p_idx:03d}{ext}"
                    local_p = os.path.join(ch_dir, fname)
                    remote_p = f"manga/{slug}/ch_{num}/{fname}"
                    tasks.append((ex.submit(download_file, full_url, local_p), local_p, remote_p))
                for fut, local_p, remote_p in tasks:
                    fut.result()
                    batch_files.append((local_p, remote_p))
                    remote_pages.append(remote_p)

            man_path = os.path.join(ch_dir, "manifest.json")
            with open(man_path, "w", encoding="utf-8") as f:
                json.dump({"zinSlug": slug, "chapterId": ch["id"], "chapterNum": num, "pages": remote_pages}, f)
            batch_files.append((man_path, f"manga/{slug}/ch_{num}/manifest.json"))
            pending_cb.append({"chapterId": ch["id"], "chapterNum": num, "totalPages": len(remote_pages), "hfBucket": HF_BUCKET, "pages": remote_pages})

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
                    post_cb({"atsuId": slug, "chapter": cb_ch})
                print(f"  [Committed+DB] {m['title']} ({len(pending_cb)} ch)")
                batch_files = []
                pending_cb = []
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    for slug in SLUGS:
        try:
            sync_manga(slug)
        except Exception as e:
            print(f"[Error] {slug}: {e}", file=sys.stderr)
