"""Best-effort downloader for media URLs exposed by a Google Photos share page.

Google Photos share links often do not provide direct access to original files
from command-line tools. This script extracts accessible `lh3.googleusercontent`
media URLs from the page and downloads what Google exposes, which may be
previews rather than original videos/photos.
"""

from __future__ import annotations

import argparse
import csv
import mimetypes
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


LH3_PATTERN = re.compile(r"https://lh3\.googleusercontent\.com/pw/[^\"'\\),\s]+")
URL_PATTERN = re.compile(r"URL=(.+)")


def read_url_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    match = URL_PATTERN.search(text)
    if not match:
        raise ValueError(f"No URL= line found in {path}")
    return match.group(1).strip()


def fetch_text(url: str, timeout: int = 30) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def strip_google_size_suffix(url: str) -> str:
    return re.sub(r"=w\d+-h\d+(?:-[a-z]+)*$", "", url)


def extract_media_urls(html: str) -> list[str]:
    urls = []
    seen = set()
    for raw_url in LH3_PATTERN.findall(html):
        cleaned = strip_google_size_suffix(raw_url)
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def candidate_download_urls(base_url: str) -> list[str]:
    return [
        f"{base_url}=d",
        f"{base_url}=w3840-h2160-no",
        f"{base_url}=w1920-h1080-no",
        base_url,
    ]


def extension_from_content_type(content_type: str | None) -> str:
    if not content_type:
        return ".bin"
    content_type = content_type.split(";", maxsplit=1)[0].strip().lower()
    if content_type == "image/jpeg":
        return ".jpg"
    if content_type == "video/mp4":
        return ".mp4"
    return mimetypes.guess_extension(content_type) or ".bin"


def download_one(url: str, output_stem: Path, timeout: int = 60) -> dict[str, str | int]:
    last_error = ""
    for candidate in candidate_download_urls(url):
        try:
            request = urllib.request.Request(candidate, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                body = response.read()
            if len(body) < 1024:
                last_error = f"response too small ({len(body)} bytes)"
                continue
            extension = extension_from_content_type(content_type)
            output_path = output_stem.with_suffix(extension)
            output_path.write_bytes(body)
            return {
                "status": "downloaded",
                "source_url": url,
                "download_url": candidate,
                "file_path": str(output_path),
                "content_type": content_type,
                "bytes": len(body),
            }
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            last_error = str(error)
    return {
        "status": "failed",
        "source_url": url,
        "download_url": "",
        "file_path": "",
        "content_type": "",
        "bytes": 0,
        "error": last_error,
    }


def write_manifest(rows: list[dict[str, str | int]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["status", "source_url", "download_url", "file_path", "content_type", "bytes", "error"]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download media exposed by a Google Photos shared album page.")
    parser.add_argument("--url-file", default=None, help="Path to a .url file containing a Google Photos share URL.")
    parser.add_argument("--url", default=None, help="Google Photos share URL.")
    parser.add_argument("--album-html", default=None, help="Use a previously downloaded album HTML file.")
    parser.add_argument("--output-dir", default="datasets/Danaone Data/google_photos_extracted")
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()

    if args.album_html:
        html = Path(args.album_html).read_text(encoding="utf-8", errors="replace")
        album_url = args.url or ""
    else:
        album_url = args.url or read_url_file(Path(args.url_file))
        html = fetch_text(album_url)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "album_page.html").write_text(html, encoding="utf-8")

    media_urls = extract_media_urls(html)
    if args.max_items is not None:
        media_urls = media_urls[: args.max_items]

    rows: list[dict[str, str | int]] = []
    for index, media_url in enumerate(media_urls, start=1):
        output_stem = output_dir / f"google_photos_media_{index:04d}"
        row = download_one(media_url, output_stem)
        rows.append(row)
        print(f"{index}/{len(media_urls)} {row['status']}: {row.get('file_path') or media_url}")

    write_manifest(rows, output_dir / "manifest.csv")
    (output_dir / "source_album_url.txt").write_text(album_url, encoding="utf-8")
    print(f"Found {len(media_urls)} candidate media URLs.")
    print(f"Saved manifest to {output_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()

