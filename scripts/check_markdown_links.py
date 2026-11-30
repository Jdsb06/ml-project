"""Check repository-relative Markdown links, images and heading fragments."""

from collections import Counter
from functools import lru_cache
from os.path import abspath
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
FENCES = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[~`]*[ \t]*$", re.M | re.S)
INLINE_CODE = re.compile(r"(`+)[^`\n]+\1")
LINK = re.compile(r"""\]\(\s*(<[^>\n]+>|(?:[^\s()]|\([^()\n]*\))+)(?:\s+["'][^\n]*?["'])?\s*\)""")
REFERENCE = re.compile(r"^ {0,3}\[[^\n\]]+\]:\s*(<[^>\n]+>|\S+)", re.M)
HTML_TARGET = re.compile(r"""<(?:a|img)\b[^>]*?\b(?:href|src)=["']([^"']+)["']""", re.I)
HTML_ID = re.compile(r"""<(?:a|h[1-6])\b[^>]*?\b(?:id|name)=["']([^"']+)["']""", re.I)


def without_fences(markdown):
    return FENCES.sub(lambda match: "\n" * match.group().count("\n"), markdown)


def anchors(path):
    content = without_fences(path.read_text(encoding="utf-8-sig"))
    result = set(HTML_ID.findall(content))
    seen = Counter()
    headings = re.findall(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", content, re.M)
    headings += re.findall(r"^([^\n]+)\n {0,3}(?:={2,}|-{2,})\s*$", content, re.M)
    for heading in headings:
        heading = re.sub(r"!?\[([^\]]+)\]\([^)]+\)", r"\1", heading)
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        number = seen[slug]
        result.add(f"{slug}-{number}" if number else slug)
        seen[slug] += 1
    return result


@lru_cache
def directory_entries(path):
    return {entry.name for entry in path.iterdir()}


def exists_with_exact_case(path):
    if not path.exists() or not path.is_relative_to(ROOT):
        return False
    parent = ROOT
    for part in path.relative_to(ROOT).parts:
        if part not in directory_entries(parent):
            return False
        parent /= part
    return True


def check(paths):
    count = 0
    failures = []
    for source in paths:
        content = INLINE_CODE.sub("", without_fences(source.read_text(encoding="utf-8-sig")))
        for pattern in (LINK, REFERENCE, HTML_TARGET):
            for match in pattern.finditer(content):
                destination = match.group(1).strip("<>")
                parts = urlsplit(destination)
                if parts.scheme or parts.netloc:
                    continue
                count += 1
                path = Path(abspath(source.parent / unquote(parts.path))) if parts.path else source
                fragment = unquote(parts.fragment)
                if not exists_with_exact_case(path) or (
                    fragment and path.suffix.lower() == ".md" and fragment not in anchors(path)
                ):
                    line = content.count("\n", 0, match.start()) + 1
                    failures.append(f"{source.relative_to(ROOT)}:{line}: {destination}")
    return count, failures


def main():
    paths = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "report/report.md"]
    count, failures = check(paths)
    print(f"Checked {count} relative links and images across {len(paths)} Markdown files.")
    for failure in failures:
        print(failure)
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
