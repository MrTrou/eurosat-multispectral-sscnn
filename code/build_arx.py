#!/usr/bin/env python3
"""Build the source cards in arx/ and arx_sources.zip from Bib.bib in citation order, keeping PDFs placed in arx/ by hand."""

import re
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LATEX = BASE_DIR / "latex"
ARX_DIR = BASE_DIR / "arx"
ZIP_FILE = BASE_DIR / "arx_sources.zip"
BODY_FILES = ["Intro.tex", "Chapter1.tex", "Chapter2.tex", "Conclusions.tex"]
CHAPTER_OF = {"Intro.tex": "введение", "Chapter1.tex": "глава 1", "Chapter2.tex": "глава 2", "Conclusions.tex": "заключение"}


def parse_bib(text: str) -> dict:
    entries = {}
    for kind, key, body in re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", text, flags=re.S):
        fields = {name: value.strip() for name, value in re.findall(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*\n", body + "\n", flags=re.S)}
        fields["type"] = kind
        entries[key] = fields
    return entries


def citation_order() -> dict:
    order, places = [], {}
    for name in BODY_FILES:
        text = (LATEX / name).read_text(encoding="utf-8")
        for group in re.findall(r"\\cite\{([^}]+)\}", text):
            for key in (k.strip() for k in group.split(",")):
                if key not in order:
                    order.append(key)
                places.setdefault(key, [])
                if CHAPTER_OF[name] not in places[key]:
                    places[key].append(CHAPTER_OF[name])
    return {key: places[key] for key in order}


def record(fields: dict) -> str:
    authors = fields["author"].replace(" and ", "; ")
    source = fields.get("journal") or fields.get("booktitle") or f"{fields.get('publisher', '')}, {fields.get('address', '')}"
    pages = fields.get("pages", "").replace("--", "-") or (f"{fields['pagetotal']} с." if "pagetotal" in fields else "")
    return f"{authors}. {fields['title']} // {source}. {fields['year']}. {pages}".strip()


def safe_name(text: str) -> str:
    return re.sub(r"[^\w\- ]", "", text, flags=re.U)[:70].strip()


def main() -> None:
    entries = parse_bib((LATEX / "Bib.bib").read_text(encoding="utf-8"))
    ARX_DIR.mkdir(parents=True, exist_ok=True)
    for stale_card in ARX_DIR.glob("*.txt"):
        stale_card.unlink()
    held_pdfs = {re.sub(r"^\d+ ", "", path.stem): path.rename(path.with_suffix(".pdf.hold")) for path in ARX_DIR.glob("*.pdf")}
    for number, (key, places) in enumerate(citation_order().items(), start=1):
        fields = entries[key]
        surname = fields["author"].split(",")[0]
        lines = [
            f"Источник {number}. Ключ в Bib.bib: {key}",
            f"Запись: {record(fields)}",
            f"Тип: {fields['type']}",
            f"Цитируется в разделах: {', '.join(places)}",
        ]
        if "doi" in fields:
            lines.append(f"DOI: {fields['doi']}")
        title = f"{surname} {safe_name(fields['title'])}"
        (ARX_DIR / f"{number:02d} {title}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if title in held_pdfs:
            held_pdfs.pop(title).rename(ARX_DIR / f"{number:02d} {title}.pdf")
    for orphan in held_pdfs.values():
        orphan.rename(orphan.with_suffix(""))

    with zipfile.ZipFile(ZIP_FILE, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ARX_DIR.iterdir()):
            archive.write(path, arcname=f"arx/{path.name}")
    print(f"{number} cards, {len(list(ARX_DIR.glob('*.pdf')))} PDFs, archive {ZIP_FILE.name}")


if __name__ == "__main__":
    main()
