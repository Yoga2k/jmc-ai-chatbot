"""Next.js-aware polite crawler to sync official public pages and 2026-2027 PDFs from www.jmc.edu into data/."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config

HEADERS = {
    "User-Agent": "JMC-Student-RAG-Assistant/1.0 (Educational College Chatbot; +https://www.jmc.edu)"
}

# Verified live Next.js routes on www.jmc.edu -> destination subfolder inside data/
JMC_KEY_ROUTES: list[tuple[str, str]] = [
    ("https://www.jmc.edu/courses", "web_synced"),
    ("https://www.jmc.edu/admission", "web_synced"),
    ("https://www.jmc.edu/feesPaymentProcedure", "admissions"),
    ("https://www.jmc.edu/placement", "placements"),
    ("https://www.jmc.edu/research", "academics"),
    ("https://www.jmc.edu/contactUs", "general"),
    ("https://www.jmc.edu/students-corner/students-facilities", "campus"),
    ("https://www.jmc.edu/students-corner/extension-activities", "clubs_nss_ncc"),
    ("https://www.jmc.edu/Centre/HumanExcellence/Deeniyath", "clubs_nss_ncc"),
    ("https://www.jmc.edu/Centre/HumanExcellence/Moral", "clubs_nss_ncc"),
    ("https://www.jmc.edu/Centre/Counselling", "campus"),
    ("https://www.jmc.edu/Centre/Healthcare", "campus"),
    ("https://www.jmc.edu/anti-ragging-cell", "general"),
    ("https://www.jmc.edu/women-empowerment-cell", "clubs_nss_ncc"),
    ("https://www.jmc.edu/iqac", "general"),
    ("https://www.jmc.edu/nirf", "general"),
    ("https://www.jmc.edu/achievements", "general"),
    ("https://www.jmc.edu/ugc-public-disclosure", "general"),
]

# Verified official JMC 2026-2027 PDFs -> smart target subfolder inside data/
JMC_PRIORITY_PDFS: list[tuple[str, str]] = [
    ("https://jmc.edu/files/PDFs/Admission/FeesPariculars/AIDED_COLLEGE_FEE_2026-2027.pdf", "admissions"),
    ("https://jmc.edu/files/PDFs/Admission/FeesPariculars/SFM_COLLEGE_FEE_2026-2027.pdf", "admissions"),
    ("https://jmc.edu/files/PDFs/Admission/FeesPariculars/SFW_COLLEGE_FEE_2026-2027.pdf", "admissions"),
    ("https://jmc.edu/files/PDFs/Admission/Brouchers/PROSPECTUS%202026-2027.pdf", "admissions"),
    ("https://jmc.edu/files/PDFs/Admission/Brouchers/JMC%20PROGRAMMES%20OFFERED%202026-2027.pdf", "admissions"),
    ("https://jmc.edu/files/PDFs/Admission/Brouchers/EILIGIBILITY-CRITERIA-2026-2027.pdf", "admissions"),
    ("https://jmc.edu/files/PDFs/Admission/Brouchers/ADMISSIONONLINE.pdf", "admissions"),
    ("https://jmc.edu/PDFs/Placement/PlacementDetails/Placement-Companies-Details-21-22.pdf", "placements"),
    ("https://jmc.edu/files/UGC/Grievance-Redressal-Committee.pdf", "general"),
    ("https://www.jmc.edu/pdf/Anti-Ragging-Committee%20Header.pdf", "general"),
    ("https://jmc.edu/PDFs/RTI/RTI-Form.pdf", "general"),
    ("https://jmc.edu/files/Navbar/BROCHURE%20-%20SINGAPEN.pdf", "clubs_nss_ncc"),
    ("https://jmc.edu/frontevent25/Graduation-Day.pdf", "circulars_notices"),
]


def _slugify(url: str) -> str:
    parsed = urlparse(url)
    slug = (parsed.path.strip("/") or "home").replace("/", "_")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", slug).strip("_")
    return slug or "page"


def _clean_pdf_filename(pdf_url: str) -> str:
    raw = unquote(Path(urlparse(pdf_url).path).name)
    fname = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")
    if not fname:
        fname = f"jmc_{_slugify(pdf_url)}.pdf"
    if not fname.lower().endswith(".pdf"):
        fname += ".pdf"
    return fname


def _route_pdf_folder(pdf_url: str) -> str:
    low = pdf_url.lower()
    if any(k in low for k in ("fee", "admission", "prospectus", "eligib", "program")):
        return "admissions"
    if "placement" in low:
        return "placements"
    if any(k in low for k in ("exam", "coe", "result", "timetable")):
        return "examinations"
    if "scholar" in low:
        return "scholarships"
    if "hostel" in low:
        return "campus/hostel"
    if "library" in low:
        return "campus/library"
    if any(k in low for k in ("event", "circular", "notice", "graduation")):
        return "circulars_notices"
    if any(k in low for k in ("nss", "ncc", "singapen", "club", "sport")):
        return "clubs_nss_ncc"
    return "web_synced"


def _html_to_clean_markdown(html: str, url: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else url

    # Remove script/style/nav/footer boilerplate
    for tag in soup(["script", "style", "noscript", "iframe", "svg", "nav", "footer", "header"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines: list[str] = []
    for elem in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        text = " ".join(elem.get_text(" ", strip=True).split())
        if len(text) < 4:
            continue
        if elem.name in ("h1", "h2", "h3", "h4"):
            prefix = "#" * int(elem.name[1])
            lines.append(f"\n{prefix} {text}")
        elif elem.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)

    deduped: list[str] = []
    seen_short: set[str] = set()
    for line in lines:
        if deduped and deduped[-1] == line:
            continue
        if len(line) < 60 and line in seen_short:
            continue
        seen_short.add(line)
        deduped.append(line)

    body = "\n".join(deduped).strip()
    return title, body


def discover_jmc_links(seed_url: str = "https://www.jmc.edu/", max_links: int = 18) -> list[str]:
    """Return verified Next.js routes on www.jmc.edu (supplemented by sitemap.xml)."""
    urls = [u for u, _ in JMC_KEY_ROUTES]
    seen = {u.rstrip("/").lower() for u in urls}

    try:
        sm = requests.get("https://www.jmc.edu/sitemap.xml", headers=HEADERS, timeout=10)
        if sm.status_code == 200:
            for loc in re.findall(r"<loc>(https?://[^<]+)</loc>", sm.text):
                norm = loc.replace("https://jmc.edu", "https://www.jmc.edu").rstrip("/")
                if norm.lower() not in seen and not norm.endswith("/about"):
                    seen.add(norm.lower())
                    urls.append(norm)
    except Exception:  # noqa: BLE001
        pass

    return urls[:max_links]


def _extract_pdf_urls_from_text(text: str, base_url: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"https?://(?:www\.)?jmc\.edu/[^\s\"'<>\\]+\.pdf", text, re.IGNORECASE):
        if raw not in seen:
            seen.add(raw)
            found.append(raw)
    for rel in re.findall(r'"(/(?:files|PDFs|pdf|frontevent25)/[^"\\]+\.pdf)"', text, re.IGNORECASE):
        full = urljoin(base_url, rel)
        if full not in seen:
            seen.add(full)
            found.append(full)
    return found


def sync_jmc_website(
    urls: list[str] | None = None,
    output_dir: Path | None = None,
    max_pages: int = 18,
    download_pdfs: bool = True,
    max_pdfs: int = 15,
) -> dict[str, Any]:
    """Crawl official www.jmc.edu Next.js pages & download official 2026-27 PDFs directly into organized data/ folders."""
    base_data_dir = config.DATA_DIR
    default_out = output_dir or config.WEB_SYNCED_DIR
    default_out.mkdir(parents=True, exist_ok=True)

    route_folder_map = {u.rstrip("/").lower(): folder for u, folder in JMC_KEY_ROUTES}
    target_urls = urls if urls else discover_jmc_links(max_links=max_pages)

    saved_pages: list[str] = []
    downloaded_pdfs: list[str] = []
    failed: list[dict[str, str]] = []
    discovered_pdfs: list[tuple[str, str]] = list(JMC_PRIORITY_PDFS)
    seen_pdf_urls = {u.lower() for u, _ in discovered_pdfs}
    synced_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 1. Fetch Next.js HTML pages and save clean Markdown into their matching data/ category folders
    for url in target_urls[:max_pages]:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            if "text/html" not in resp.headers.get("Content-Type", "").lower():
                continue

            if download_pdfs:
                for pdf_u in _extract_pdf_urls_from_text(resp.text, url):
                    if pdf_u.lower() not in seen_pdf_urls:
                        seen_pdf_urls.add(pdf_u.lower())
                        discovered_pdfs.append((pdf_u, _route_pdf_folder(pdf_u)))

            title, body = _html_to_clean_markdown(resp.text, url)
            if len(body) < 100:
                continue

            sub = route_folder_map.get(url.rstrip("/").lower(), "")
            dest_dir = (base_data_dir / sub) if (sub and output_dir is None) else default_out
            dest_dir.mkdir(parents=True, exist_ok=True)

            out_file = dest_dir / f"jmc_web_{_slugify(url)}.md"
            md = (
                f"# {title}\n\n"
                f"- **Source URL:** {url}\n"
                f"- **Synced At:** {synced_at}\n\n"
                f"---\n\n"
                f"{body}\n"
            )
            out_file.write_text(md, encoding="utf-8")
            saved_pages.append(out_file.relative_to(base_data_dir).as_posix() if output_dir is None else out_file.name)
        except Exception as exc:  # noqa: BLE001
            failed.append({"url": url, "error": str(exc)})

    # 2. Download official JMC 2026-27 PDFs directly into organized data/ folders
    if download_pdfs:
        for pdf_url, folder in discovered_pdfs[:max_pdfs]:
            try:
                p_resp = requests.get(pdf_url, headers=HEADERS, timeout=25)
                p_resp.raise_for_status()
                ctype = p_resp.headers.get("Content-Type", "").lower()
                if "pdf" not in ctype and not p_resp.content.startswith(b"%PDF"):
                    continue
                if len(p_resp.content) > 25 * 1024 * 1024:  # Skip oversized >25MB photo galleries
                    continue
                dest_dir = (base_data_dir / folder) if output_dir is None else (default_out / "pdfs")
                dest_dir.mkdir(parents=True, exist_ok=True)
                fname = _clean_pdf_filename(pdf_url)
                out_pdf = dest_dir / fname
                out_pdf.write_bytes(p_resp.content)
                downloaded_pdfs.append(out_pdf.relative_to(base_data_dir).as_posix() if output_dir is None else fname)
            except Exception as exc:  # noqa: BLE001
                failed.append({"url": pdf_url, "error": str(exc)})

    return {
        "saved_files": saved_pages,
        "downloaded_pdfs": downloaded_pdfs,
        "failed": failed,
        "synced_at": synced_at,
    }
