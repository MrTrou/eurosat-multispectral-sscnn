import re
import unittest
from pathlib import Path

LATEX = Path(__file__).resolve().parents[2] / "latex"
BODY_FILES = ["Intro.tex", "Chapter1.tex", "Chapter2.tex", "Conclusions.tex"]
AUTHOR_FILES = BODY_FILES + ["Title.tex", "Assignment.tex", "Progress.tex", "Presentation.tex", "Generated.tex"]
CLICHES = ["в данной работе", "в настоящей работе", "следует отметить", "является актуальной",
           "в сухом остатке", "эксперимент",
           "выступает в роли", "выступает альтернативой", "служит критерием", "служит напоминанием", "не только", "не просто"]
ABBREVIATIONS = ["рис.", "табл.", "п.п.", "т.е.", "т.д.", "т.п.", "гг.", "г.", "тыс.", "млн.", "см.", "англ.", "ст.", "преп.",
                 "доц.", "каф.", "к.т.н.", "к.ф.-м.н.", "д.ф.-м.н.", "Ф.", "И.", "О.", "А.", "В.", "Г.", "С.", "Ю.", "Т.", "Н.",
                 "Э.", "Р.", "М.", "Д.", "Л.", "Е."]


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def read(name: str) -> str:
    return strip_comments((LATEX / name).read_text(encoding="utf-8"))


def body_text() -> str:
    return "\n".join(read(name) for name in BODY_FILES)


def existing(names):
    return [n for n in names if (LATEX / n).exists()]


class CharacterNormsTest(unittest.TestCase):
    def test_no_letter_yo_and_no_long_dashes(self):
        for name in existing(AUTHOR_FILES + ["Bib.bib"]):
            text = read(name)
            with self.subTest(file=name):
                self.assertNotIn("ё", text.lower())
                self.assertNotIn("---", text)
                self.assertNotIn("\u2014", text)
                self.assertNotIn("\u2013", text)

    def test_no_forbidden_phrases(self):
        text = body_text().lower()
        for phrase in CLICHES:
            with self.subTest(phrase=phrase):
                self.assertNotIn(phrase, text)

    def test_no_manual_emphasis_or_extra_lists(self):
        text = body_text()
        for command in (r"\textbf", r"\textit", r"\begin{itemize}", r"\begin{enumerate}"):
            with self.subTest(command=command):
                self.assertNotIn(command, text)

    def test_decimal_numbers_use_points(self):
        text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", body_text())
        self.assertIsNone(re.search(r"\d,\d", text))


class HeadingTest(unittest.TestCase):
    def test_headings_have_at_least_five_cyrillic_words(self):
        text = body_text()
        for command, title in re.findall(r"\\(chapter|section|subsection)\{((?:[^{}]|\{[^{}]*\})*)\}", text):
            words = re.findall(r"[А-Яа-я]+(?:-[А-Яа-я]+)*", title)
            with self.subTest(title=title):
                self.assertGreaterEqual(len(words), 5)


class ParagraphTest(unittest.TestCase):
    ENVIRONMENTS = r"\\begin\{(equation|table|figure|practiceTasks)\*?\}.*?\\end\{\1\*?\}"

    def paragraphs(self, name):
        text = read(name)
        text = re.sub(r"\\(intro|conclusion|chapter\{.*?\}.*|section\{.*?\}.*|subsection\{.*?\}.*|input\{.*?\})", "", text)
        text = re.sub(r"\s*\\begin\{equation\*?\}.*?\\end\{equation\*?\}\s*", " EQ ", text, flags=re.S)
        text = re.sub(self.ENVIRONMENTS, " ", text, flags=re.S)
        return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    def sentences(self, paragraph):
        for abbreviation in ABBREVIATIONS:
            paragraph = paragraph.replace(abbreviation, abbreviation.replace(".", ""))
        paragraph = re.sub(r"\\[a-zA-Z]+\{[^}]*\}|\$[^$]*\$", "X", paragraph)
        return len(re.findall(r"[.!?](?:\s|$|~)", paragraph + " "))

    def test_every_paragraph_has_two_or_three_sentences(self):
        for name in BODY_FILES:
            for paragraph in self.paragraphs(name):
                if paragraph.startswith("\\begin") or paragraph.startswith("\\newcommand"):
                    continue
                with self.subTest(file=name, paragraph=paragraph[:60]):
                    self.assertGreaterEqual(self.sentences(paragraph), 2)
                    self.assertLessEqual(self.sentences(paragraph), 3)


class ReferenceOrderTest(unittest.TestCase):
    def test_every_float_is_referenced_before_it_appears(self):
        text = body_text()
        for kind in ("fig", "tab"):
            env = "figure" if kind == "fig" else "table"
            for match in re.finditer(r"\\begin\{%s\}.*?\\label\{(%s:[^}]+)\}" % (env, kind), text, flags=re.S):
                label = match.group(1)
                first_reference = text.find("\\ref{%s}" % label)
                with self.subTest(label=label):
                    self.assertNotEqual(first_reference, -1)
                    self.assertLess(first_reference, match.start())


class BibliographyTest(unittest.TestCase):
    def entries(self):
        return re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", read("Bib.bib"), flags=re.S)

    def test_every_cite_exists_and_every_entry_is_cited(self):
        cited = set()
        for group in re.findall(r"\\cite\{([^}]+)\}", body_text()):
            cited.update(key.strip() for key in group.split(","))
        keys = {key for _, key, _ in self.entries()}
        self.assertEqual(cited - keys, set())
        self.assertEqual(keys - cited, set())

    def test_books_have_pagetotal_and_english_entries_are_marked(self):
        for kind, key, body in self.entries():
            with self.subTest(key=key):
                if kind == "book":
                    self.assertIn("pagetotal", body)
                    self.assertNotRegex(body, r"\bpages\s*=")
                if re.search(r"hyphenation\s*=\s*\{english\}", body):
                    self.assertIn("language    = {english}", body)

    def test_source_mix_matches_department_requirements(self):
        entries = self.entries()
        foreign = [k for _, k, b in entries if re.search(r"hyphenation\s*=\s*\{english\}", b)]
        self.assertGreaterEqual(len(entries), 15)
        self.assertGreaterEqual(len(foreign), 4)
        self.assertLessEqual(len(foreign) * 2, len(entries))
        periodicals = [b for kind, _, b in entries if kind == "article"]
        recent = [b for b in periodicals if int(re.search(r"year\s*=\s*\{(\d{4})\}", b).group(1)) > 2010]
        self.assertGreaterEqual(len(recent), 3)
        twentyfirst = [b for _, _, b in entries if int(re.search(r"year\s*=\s*\{(\d{4})\}", b).group(1)) >= 2001]
        self.assertGreaterEqual(len(twentyfirst), 10)


class GeneratedNumbersTest(unittest.TestCase):
    def test_every_number_macro_used_in_text_is_generated(self):
        generated = LATEX / "Generated.tex"
        if not generated.exists():
            self.skipTest("Generated.tex is produced by code/report_numbers.py")
        defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", generated.read_text(encoding="utf-8")))
        used = set()
        for name in BODY_FILES:
            used.update(re.findall(r"\\((?:Num\w+|table\w+Rows))", read(name)))
        self.assertEqual(used - defined, set())


class TaskMappingTest(unittest.TestCase):
    def test_conclusion_answers_each_task(self):
        intro = read("Intro.tex")
        tasks = re.search(r"\\begin\{practiceTasks\}(.*?)\\end\{practiceTasks\}", intro, flags=re.S).group(1)
        task_count = len(re.findall(r"\\item", tasks))
        conclusion = read("Conclusions.tex")
        results = re.findall(r"(?m)^\S+ результат\.", conclusion)
        self.assertEqual(task_count, 5)
        self.assertEqual(len(results), task_count)


if __name__ == "__main__":
    unittest.main()
