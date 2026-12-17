#!/usr/bin/env python3
"""Export public revision history from The Betweenlands Wiki on Fandom.

Dependencies: requests, beautifulsoup4, markdownify.
"""

import argparse
import re
import sys
import time
from contextlib import nullcontext
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urljoin, urlsplit
from zipfile import BadZipFile, ZipFile

import requests
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DOMAIN = "https://the-betweenlands.fandom.com"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "datasets/bl_history"
# MediaWiki reserves '#' for section fragments, so it cannot occur in a page title.
SEPARATOR = " # "
UNSAFE_FILENAME_CHAR = re.compile(r'[<>:"/\\|?*#%\x00-\x1f]')


class WikiAPI:
    def __init__(self, session, delay):
        self.session = session
        self.delay = delay
        self.next_request = 0.0

    def request(self, **params):
        time.sleep(max(0, self.next_request - time.monotonic()))
        response = self.session.get(
            DOMAIN + "/api.php",
            params={"format": "json", "formatversion": 2, **params},
            timeout=(10, 90),
        )
        self.next_request = time.monotonic() + self.delay
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            error = data["error"]
            raise RuntimeError(f"{params}: {error['code']}: {error['info']}")
        return data

    def query(self, **params):
        continuation = {}
        while True:
            data = self.request(action="query", **params, **continuation)
            yield data["query"]
            continuation = data.get("continue")
            if not continuation:
                return

    def pages(self, title):
        if title:
            page = self.request(action="query", prop="info", titles=title)["query"]["pages"][0]
            if "missing" in page or "invalid" in page:
                raise RuntimeError(f"Page not found: {title}")
            yield page
            return

        for batch in self.query(generator="allpages", gapnamespace=0, gaplimit="max", prop="info"):
            yield from batch["pages"]

    def revisions(self, page_id):
        for batch in self.query(
            prop="revisions", pageids=page_id, rvprop="ids|timestamp|flags",
            rvlimit="max", rvdir="newer",
        ):
            page = batch["pages"][0]
            if "missing" in page:
                raise RuntimeError(f"Page disappeared during collection: {page_id}")
            yield from page["revisions"]

    def revision_html(self, page_id, revision_id):
        result = self.request(
            action="parse", oldid=revision_id, prop="text|revid", disableeditsection=1,
        )["parse"]
        if result["revid"] != revision_id or result["pageid"] != page_id:
            raise RuntimeError(f"Unexpected page or revision for oldid={revision_id}")
        return result["text"]


def filename_stem(title, timestamp, revision_id):
    safe_title = UNSAFE_FILENAME_CHAR.sub(lambda m: f"%{ord(m[0]):02X}", title)
    suffix = f"{SEPARATOR}{timestamp.replace(':', '-')}_{revision_id}"
    limit = 255 - len(suffix) - len(".html")
    if len(safe_title.encode("utf-8")) > limit:
        # The complete title is still available in both files.
        safe_title = safe_title.encode("utf-8")[:limit - 3].decode("utf-8", "ignore") + "…"
    return safe_title + suffix


def html_document(title, fragment):
    title = escape(title)
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<base href="{DOMAIN}/wiki/"><title>{title}</title></head>\n'
        f'<body><h1>{title}</h1><main>{fragment}</main></body></html>\n'
    )


def format_infoboxes(body, soup):
    for heading in body.select("aside h2"):
        prefix = "Infobox: " if "pi-title" in heading.get("class", []) else "[Aside block] "
        heading.insert(0, prefix)

    for box in body.select("aside.portable-infobox"):
        for field in box.select(".pi-data"):
            label = field.select_one(":scope > .pi-data-label")
            value = field.select_one(":scope > .pi-data-value")
            if label is None or value is None:
                continue
            items = field.find_previous_sibling()
            if items is None or items.name != "ul" or "infobox-fields" not in items.get("class", []):
                items = soup.new_tag("ul", attrs={"class": "infobox-fields"})
                field.insert_before(items)
            item = soup.new_tag("li")
            name = soup.new_tag("strong")
            name.extend(label.contents)
            item.append(name)
            item.append(": ")
            item.extend(value.contents)
            items.append(item)
            field.decompose()


def format_table_headers(body, soup):
    for table in body.find_all("table"):
        rows = table.select(":scope > tr, :scope > :is(thead, tbody) > tr", limit=2)
        if len(rows) < 2:
            continue
        title_row, column_row = rows
        title_cells = title_row.find_all(["th", "td"], recursive=False)
        columns = column_row.find_all(["th", "td"], recursive=False)
        if len(title_cells) != 1 or len(columns) < 2:
            continue
        title_cell = title_cells[0]
        if (
            title_cell.name != "th"
            or title_cell.get("colspan", "").strip() != str(len(columns))
            or title_cell.has_attr("rowspan")
            or table.find("caption", recursive=False)
            or not title_cell.get_text(strip=True)
            or any(cell.has_attr("colspan") or cell.has_attr("rowspan") for cell in columns)
        ):
            continue
        # MediaWiki templates often mix th with bold td cells in the label row.
        if not all(is_column_label(cell) for cell in columns):
            continue
        caption = soup.new_tag("caption")
        caption.extend(title_cell.contents)
        table.insert(0, caption)
        title_row.decompose()
        for cell in columns:
            cell.name = "th"


def is_column_label(cell):
    if cell.name == "th":
        return True
    bold = cell.find(["b", "strong"], recursive=False)
    return bold is not None and bold.get_text(strip=True) == cell.get_text(strip=True)


class WikiMarkdownConverter(MarkdownConverter):
    def convert_img(self, el, text, parent_tags):
        # Keep image-only table cells, including recipe diagrams. Most inline
        # icons just repeat the text already present in their cell.
        cell = el.find_parent(["td", "th"])
        if cell is None or cell.get_text(strip=True):
            return ""
        for attribute in ("data-src", "src"):
            source = el.get(attribute, "").strip()
            if not source:
                continue
            try:
                url = urljoin(DOMAIN + "/wiki/", source)
                parts = urlsplit(url)
            except ValueError:
                continue
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                continue
            label = " ".join(el.get("alt", "").split()) or "Image"
            label = re.sub(r"([\\\[\]])", r"\\\1", label)
            url = quote(url, safe=":/?#[]@!$&'*+,;=%")
            return f" [{label}](<{url}>) "
        return ""

    def convert_td(self, el, text, parent_tags):
        return super().convert_td(el, text.replace("|", r"\|"), parent_tags)

    def convert_th(self, el, text, parent_tags):
        return super().convert_th(el, text.replace("|", r"\|"), parent_tags)


def markdown_document(title, html):
    soup = BeautifulSoup(html, "html.parser")
    main = soup.main
    body = main.select_one(".mw-parser-output")
    if body is None:
        body = main
    history = body.select_one("#History")
    if history is None:
        candidates = reversed(list(body.find_all(recursive=False)))
    else:
        while history.parent is not body:
            history = history.parent
        candidates = history.find_next_siblings()
    for element in candidates:
        if element.name == "table" and "margin: auto; width: 85%" in element.get("style", ""):
            element.decompose()
        elif history is None:
            break

    format_table_headers(body, soup)
    format_infoboxes(body, soup)
    content = WikiMarkdownConverter(strip=["a"]).convert(str(body))
    content = re.sub(r"\n[\n\s]+\n", "\n\n", content)
    content = re.sub(r"(?:\[\]|\(\))\s*\n", "\n", content)
    return f"# {title}\n\n{content.strip()}\n"


def write_atomic(path, content):
    # Keep incomplete files from being mistaken for finished exports on restart.
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False,
    )
    temp_path = Path(file.name)
    try:
        with file:
            file.write(content)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def export_revision(api, page, revision, sources, docs, archive):
    page_title = page["title"]
    revision_id = revision["revid"]
    stem = filename_stem(page_title, revision["timestamp"], revision_id)
    html_path = sources / f"{stem}.html"
    md_path = docs / f"{stem}.md"
    html = None
    has_local_html = html_path.is_file()
    archived_html = None
    if not has_local_html and archive is not None:
        try:
            archived_html = archive.getinfo(f"sources/{html_path.name}")
        except KeyError:
            pass

    if not has_local_html and archived_html is None:
        html = html_document(page_title, api.revision_html(page["pageid"], revision_id))
        write_atomic(html_path, html)

    if page.get("redirect", False):
        md_path.unlink(missing_ok=True)
        return html is not None
    if md_path.exists():
        return html is not None

    if html is None:
        if archived_html is None:
            html = html_path.read_text(encoding="utf-8")
        else:
            html = archive.read(archived_html).decode("utf-8")
    write_atomic(md_path, markdown_document(page_title, html))
    return True


def collect(api, output, title, archive=None):
    sources = output / "sources"
    docs = output / "docs"
    for directory in (sources, docs):
        directory.mkdir(parents=True, exist_ok=True)

    print("Fetching page list...", flush=True)
    pages = list(api.pages(title))
    page_total = len(pages)
    print(f"Found {page_total} pages. Exporting to {output.resolve()}", flush=True)

    saved = existing = hidden = 0
    for page_number, page in enumerate(pages, start=1):
        page_id, page_title = page["pageid"], page["title"]
        revisions = list(api.revisions(page_id))
        revision_total = len(revisions)
        next_update = time.monotonic()
        for revision_number, revision in enumerate(revisions, start=1):
            if "texthidden" in revision:
                hidden += 1
                print(f"Hidden revision: {page_title} (oldid={revision['revid']})", file=sys.stderr)
            elif export_revision(api, page, revision, sources, docs, archive):
                saved += 1
            else:
                existing += 1

            now = time.monotonic()
            if now >= next_update or revision_number == revision_total:
                print(
                    f"[Page {page_number}/{page_total}] {page_title} "
                    f"[revisions {revision_number}/{revision_total}] "
                    f"Exported: {saved}, already present: {existing}, hidden: {hidden}",
                    flush=True,
                )
                next_update = now + 5

    print(f"Pages: {page_total}; exported: {saved}; already present: {existing}; hidden: {hidden}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Export directory")
    parser.add_argument("--page", help="Export just one page by title")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between API requests")
    args = parser.parse_args()
    if not 0 <= args.delay < float("inf"):
        parser.error("--delay must be finite and non-negative")

    with requests.Session() as session:
        session.headers["User-Agent"] = "BetweenlandsCorpusHistory/1.0 (MediaWiki revision export)"
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount(DOMAIN + "/", HTTPAdapter(max_retries=retry))
        try:
            archive_path = args.output / "sources.zip"
            with (ZipFile(archive_path) if archive_path.is_file() else nullcontext()) as archive:
                collect(WikiAPI(session, args.delay), args.output, args.page, archive)
        except (requests.RequestException, OSError, RuntimeError, BadZipFile) as error:
            parser.exit(1, f"Export interrupted: {error}\n")


if __name__ == "__main__":
    main()
