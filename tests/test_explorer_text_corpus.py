"""Regression tests for Semantic Studio-compatible imports."""
import io
import tarfile
import unittest
import zipfile

from webapp.backend.app.text_corpus import read_files, read_tgz, read_zip, use_folder_labels


DOCUMENTS = {
    "science/same.txt": b"Solar wind plasma",
    "literature/same.txt": b"A poem about a river",
    "literature/note.md": b"# Reading notes",
    "metadata.csv": b"path,label,title,split,collection\nscience/same.txt,Physics,Solar wind,Test,A\n",
    ".hidden/ignored.txt": b"hidden",
}


def zip_data(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, data in files.items():
            archive.writestr(path, data)
    return stream.getvalue()


class TextCorpusTests(unittest.TestCase):
    def test_same_paths_and_metadata_for_folders_and_archives(self):
        folder = read_files((path, len(data), io.BytesIO(data)) for path, data in DOCUMENTS.items())
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for path, data in DOCUMENTS.items():
                info = tarfile.TarInfo("./" + path)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        self.assertEqual(read_tgz(stream.getvalue()), folder)
        self.assertEqual(read_zip(zip_data(DOCUMENTS)), folder)
        self.assertEqual(read_zip(zip_data({"finder/" + p: d for p, d in DOCUMENTS.items()})), folder)
        items, warnings = folder
        self.assertEqual(warnings, [])
        self.assertEqual([d["id"] for d in items], ["literature/note.md", "literature/same.txt", "science/same.txt"])
        self.assertEqual(items[-1]["metadata"], {
            "title": "Solar wind", "label": "Physics", "split": "test", "collection": "A",
        })
        use_folder_labels(items)
        self.assertEqual(items[0]["metadata"]["label"], "literature")
        self.assertEqual(items[-1]["metadata"]["label"], "Physics")

    def test_separate_csv_takes_precedence_and_reports_unmatched_paths(self):
        csv = io.BytesIO(b"path,label\nscience/same.txt,Science\nmissing.txt,Missing\n")
        items, warnings = read_zip(zip_data(DOCUMENTS), csv)
        self.assertEqual(items[-1]["metadata"], {"title": "same.txt", "label": "Science"})
        self.assertEqual(warnings, ["No document matches metadata path: missing.txt"])

    def test_tex_files_are_preserved_as_plain_text(self):
        items, warnings = read_zip(zip_data({"paper.tex": b"\\section{Introduction}"}))
        self.assertEqual(items[0]["text"], r"\section{Introduction}")
        self.assertEqual(warnings, [])

    def test_paths_are_not_silently_rewritten(self):
        for path in ("../outside.txt", "/outside.txt", "a/../outside.txt"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "unsafe relative path"):
                read_zip(zip_data({path: b"content"}))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_files([("a.txt", 1, io.BytesIO(b"x")), ("a.txt", 1, io.BytesIO(b"y"))])


if __name__ == "__main__":
    unittest.main()
