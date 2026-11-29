import pytest

from rater import ingest
from rater.ingest import IngestError, classify_link, fetch


def test_classify_links():
    assert classify_link("https://drive.google.com/file/d/abc123/view?usp=sharing") == "gdrive"
    assert classify_link("https://drive.google.com/open?id=abc123") == "gdrive"
    assert classify_link("https://example.com/class.mp4") == "http"


def test_rejects_youtube():
    with pytest.raises(IngestError, match="YouTube"):
        classify_link("https://www.youtube.com/watch?v=x")


def test_rejects_drive_folder_and_bad_scheme():
    with pytest.raises(IngestError, match="folder"):
        classify_link("https://drive.google.com/drive/folders/xyz")
    with pytest.raises(IngestError):
        classify_link("file:///etc/passwd")


def test_rejects_private_ip(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.0.0.5", 443))])
    with pytest.raises(IngestError, match="public"):
        fetch(None, "https://internal.example/x.mp4", tmp_path)


class _Resp:
    def __init__(self, headers, redirect=False, body=b"<html>"):
        self.headers, self.is_redirect, self._body = headers, redirect, body
    def raise_for_status(self): pass
    def iter_content(self, n): yield self._body
    def __enter__(self): return self
    def __exit__(self, *a): pass


def test_rejects_html_response(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _Resp({"content-type": "text/html; charset=utf-8"}))
    with pytest.raises(IngestError, match="web page"):
        fetch(None, "https://example.com/page", tmp_path)


def test_redirect_to_private_ip_is_blocked(monkeypatch, tmp_path):
    """Every redirect hop is re-checked, so a public URL can't bounce the server to an internal address."""
    ips = {"public.example": "93.184.216.34", "internal.example": "10.1.2.3"}
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda host, *a, **k: [(2, 1, 6, "", (ips[host], 443))])
    monkeypatch.setattr(ingest.requests, "get",
                        lambda url, **k: _Resp({"location": "http://internal.example/secret"}, redirect=True))
    with pytest.raises(IngestError, match="public"):
        fetch(None, "https://public.example/video.mp4", tmp_path)


def test_downloads_direct_video(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _Resp({"content-type": "video/mp4"}, body=b"\x00" * 2048))
    p = fetch(None, "https://example.com/class.mp4", tmp_path)
    assert p.exists() and p.stat().st_size == 2048


def test_upload_wins_and_nothing_given(tmp_path):
    f = tmp_path / "v.mp4"; f.write_bytes(b"x")
    assert fetch(str(f), "https://example.com/x.mp4", tmp_path) == f
    with pytest.raises(IngestError, match="Upload"):
        fetch(None, "  ", tmp_path)


def test_network_failures_become_friendly_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    def refuse(*a, **k): raise ingest.requests.ConnectionError("refused")
    monkeypatch.setattr(ingest.requests, "get", refuse)
    with pytest.raises(IngestError, match="Couldn't download"):
        fetch(None, "https://example.com/x.mp4", tmp_path)


def test_http_error_status_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])

    class R404(_Resp):
        status_code = 404
        def raise_for_status(self): raise ingest.requests.HTTPError("404 Client Error", response=self)
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: R404({"content-type": "text/plain"}))
    with pytest.raises(IngestError, match="404"):
        fetch(None, "https://example.com/missing.mp4", tmp_path)


@pytest.mark.parametrize("link", [
    "https://drive.google.com/file/d/1AbC_def-GHIjkl/view?usp=sharing",
    "https://drive.google.com/open?id=1AbC_def-GHIjkl",
    "https://drive.google.com/uc?id=1AbC_def-GHIjkl&export=download",
])
def test_drive_links_download_the_file_through_drives_direct_url(monkeypatch, tmp_path, link):
    """Regression: gdown 6 dropped the `fuzzy` argument, so every Drive link failed with a misleading message."""
    seen = []
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("142.250.1.1", 443))])
    monkeypatch.setattr(ingest.requests, "get",
                        lambda url, **k: seen.append(url) or _Resp({"content-type": "video/mp4"}, body=b"\x00" * 4096))
    p = fetch(None, link, tmp_path)
    assert seen[0] == "https://drive.usercontent.google.com/download?id=1AbC_def-GHIjkl&export=download&confirm=t"
    assert p.exists() and p.stat().st_size == 4096


def test_drive_page_instead_of_video_explains_sharing(monkeypatch, tmp_path):
    """A private file redirects to a sign-in page and a busy one to a quota page: both arrive as HTML."""
    monkeypatch.setattr(ingest.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("142.250.1.1", 443))])
    monkeypatch.setattr(ingest.requests, "get", lambda *a, **k: _Resp({"content-type": "text/html"}))
    with pytest.raises(IngestError, match="Anyone with the link"):
        fetch(None, "https://drive.google.com/file/d/1AbC_def-GHIjkl/view", tmp_path)


def test_drive_link_without_a_file_id(tmp_path):
    with pytest.raises(IngestError, match="file ID"):
        fetch(None, "https://drive.google.com/drive/my-drive", tmp_path)


def test_missing_upload_falls_back_to_link_or_asks_again(monkeypatch, tmp_path):
    gone = str(tmp_path / "deleted.mp4")
    monkeypatch.setattr(ingest, "_download_http", lambda url, dest: dest)
    assert fetch(gone, "https://example.com/x.mp4", tmp_path).name == "recording.mp4"
    with pytest.raises(IngestError, match="upload the recording again"):
        fetch(gone, "", tmp_path)
