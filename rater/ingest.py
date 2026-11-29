"""Get the recording onto local disk: an upload, a Google Drive share link, or a direct public URL."""
from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urljoin, urlparse

import requests

MAX_BYTES = 2 * 1024 ** 3


class IngestError(ValueError):
    pass


def classify_link(url: str) -> Literal["gdrive", "http"]:
    u = urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise IngestError("Please give an http(s) link to a video file, or upload the file.")
    host = u.hostname.lower()
    if host.endswith(("youtube.com", "youtu.be")):
        raise IngestError("YouTube links aren't supported. Please upload the file or use a Google Drive link.")
    if host in ("drive.google.com", "docs.google.com"):
        if "/folders/" in u.path:
            raise IngestError("That is a Drive folder. Please link the video file itself.")
        return "gdrive"
    return "http"


def _check_public(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise IngestError(f"Couldn't find the server '{host}'.") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise IngestError("That link doesn't point to a public server.")


def _download_http(url: str, dest: Path) -> Path:
    try:
        return _download_http_checked(url, dest)
    except requests.HTTPError as e:
        code = getattr(e.response, "status_code", "an error")
        raise IngestError(f"Couldn't download the video: the server answered {code}. "
                          "Check that the link opens in a browser without signing in.") from e
    except (requests.RequestException, UnicodeError) as e:
        raise IngestError("Couldn't download the video from that link. "
                          "Check that it opens in a browser without signing in.") from e


def _download_http_checked(url: str, dest: Path) -> Path:
    for _ in range(5):                       # follow redirects by hand so every hop is checked
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise IngestError("That link redirects somewhere that isn't a web address.")
        _check_public(u.hostname)
        with requests.get(url, stream=True, timeout=30, allow_redirects=False) as r:
            if getattr(r, "is_redirect", False):
                url = urljoin(url, r.headers.get("location", ""))
                continue
            r.raise_for_status()
            if "text/html" in r.headers.get("content-type", ""):
                raise IngestError("That link opens a web page, not a video file. Use a direct link or upload the file.")
            size = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise IngestError("The file is larger than 2 GB.")
                    f.write(chunk)
            return dest
    raise IngestError("That link redirects too many times.")


DRIVE_MSG = ("Couldn't download from Google Drive. Make sure the file is shared as 'Anyone with the link'. "
             "If it is, Drive may be limiting downloads of that file right now: try again later or upload the file.")


def gdrive_id(url: str) -> str:
    u = urlparse(url.strip())
    m = re.search(r"/d/([\w-]{10,})", u.path)
    if m:
        return m.group(1)
    ids = parse_qs(u.query).get("id")
    if ids and re.fullmatch(r"[\w-]{10,}", ids[0]):
        return ids[0]
    raise IngestError("Couldn't find the file ID in that Google Drive link. Use the video file's Share link.")


def _download_gdrive(url: str, dest: Path) -> Path:
    """Drive's direct download URL; confirm=t skips the "can't scan for viruses" page shown for large files.
    Goes through the same hop-by-hop checked download as any other link."""
    direct = f"https://drive.usercontent.google.com/download?id={gdrive_id(url)}&export=download&confirm=t"
    try:
        return _download_http_checked(direct, dest)
    except IngestError as e:
        if "larger than" in str(e):
            raise
        raise IngestError(DRIVE_MSG) from e          # a sign-in page (private) or a quota page arrives as HTML
    except (requests.RequestException, UnicodeError) as e:
        raise IngestError(DRIVE_MSG) from e


def fetch(upload_path: str | None, link: str | None, workdir: Path) -> Path:
    if upload_path and Path(upload_path).exists():
        return Path(upload_path)
    if not link or not link.strip():
        if upload_path:     # e.g. the previous job already deleted it
            raise IngestError("The uploaded file is no longer available: please upload the recording again.")
        raise IngestError("Upload a class recording or paste a link to one.")
    dest = workdir / "recording.mp4"
    kind = classify_link(link)
    return _download_gdrive(link.strip(), dest) if kind == "gdrive" else _download_http(link.strip(), dest)
