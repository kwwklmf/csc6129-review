"""Validate the static site and produce a deterministic offline archive."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import json
import re

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "docs"
ZIP = SITE / "csc6129-offline.zip"
WEEKS = ["3", "4-5", "6", "7", "8", "9", "10", "11", "12"]
HTML = ["index.html", "topics.html", "sample-final.html", "exercises.html", "methods.html"]
HTML += [f"lecture-{w}.html" for w in WEEKS]
ASSETS = ["reader.css", "compact.css", "reader.js", "search.js", "methods.css", "methods.js", ".nojekyll"]
FILES = sorted(HTML + ASSETS)


class Page(HTMLParser):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.ids = set()
        self.links = []
        self.math = self.proofs = self.open = 0
        data = (SITE / name).read_text(encoding="utf-8")
        self.feed(data)
        self.close()
        assert self.math == data.count("<math "), name
        assert not re.search(r"∯|\\[a-zA-Z]+|\$|<annotation|<merror", data), name
        assert 'id="query"' in data and 'class="mode"' in data

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        key = d.get("id")
        if key:
            assert key not in self.ids, (self.name, key)
            self.ids.add(key)
        if tag in ("a", "script", "link"):
            target = d.get("href") or d.get("src")
            if target:
                self.links.append(target)
        if tag == "details":
            self.proofs += 1
            self.open += "open" in d
        if tag == "math":
            self.math += 1

    def verify(self, target, pages):
        u = urlsplit(target)
        assert not (u.netloc or u.scheme), target
        name = u.path or self.name
        assert name in FILES or name == ZIP.name, (self.name, target)
        if u.fragment:
            assert u.fragment in pages[name].ids, (self.name, target)


pages = {n: Page(n) for n in HTML}
extra = {p.name for p in SITE.iterdir()} - set(FILES + [ZIP.name, ".DS_Store"])
assert not extra, extra
for page in pages.values():
    for href in page.links:
        page.verify(href, pages)
index = json.loads((SITE / "search.js").read_text().split(" = ", 1)[1].strip().rstrip(";"))
for item in index:
    pages["index.html"].verify(item["url"], pages)
assert len({i["url"] for i in index}) == len(index) == 134
lectures = [p for n, p in pages.items() if n.startswith("lecture")]
assert sum(p.proofs for p in lectures) == 53
assert sum(p.open for p in lectures) == 23
assert pages["exercises.html"].proofs == pages["exercises.html"].open == 60
assert pages["sample-final.html"].proofs == 10 and pages["sample-final.html"].open == 0
assert all(f"a{a}-{problem}-{part}" in pages["exercises.html"].ids
           for a in (1, 2) for problem in (1, 2, 3) for part in "abcd")
assert all(f"q{q}-{part}" in pages["sample-final.html"].ids
           for q in (1, 2, 3) for part in ("abcd" if q == 1 else "abc"))
assert all(not (SITE / f).is_symlink() for f in FILES)
with ZipFile(ZIP, "w") as z:
    for name in FILES:
        info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        z.writestr(info, (SITE / name).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
with ZipFile(ZIP) as z:
    assert z.testzip() is None and z.namelist() == FILES
    for name in FILES:
        assert z.read(name) == (SITE / name).read_bytes()
print(f"{len(HTML)} pages, {sum(len(p.links) for p in pages.values())} static links and assets,"
      f" {len(index)} search targets, {len(FILES)} offline files, {ZIP.stat().st_size} bytes")
