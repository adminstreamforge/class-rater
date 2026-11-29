"""Redact names, emails and embedded images from an exported AI chat log.

Usage: python scripts/redact_history.py in.md names.txt out.md
names.txt (git-ignored, in submission/) holds one name per line: teachers and children seen in the samples.
"""
import re
import sys
from pathlib import Path


def redact(text: str, names: list[str]) -> str:
    for n in sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True):
        text = re.sub(re.escape(n), "[name]", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "[image removed]", text)
    text = re.sub(r"data:image/[a-z]+;base64,[A-Za-z0-9+/=]+", "[image removed]", text)
    return text


def main() -> None:
    src, names_file, dst = map(Path, sys.argv[1:4])
    names = names_file.read_text(encoding="utf-8").splitlines()
    dst.write_text(redact(src.read_text(encoding="utf-8"), names), encoding="utf-8")
    print(f"Redacted {len([n for n in names if n.strip()])} names -> {dst}")


if __name__ == "__main__":
    main()
