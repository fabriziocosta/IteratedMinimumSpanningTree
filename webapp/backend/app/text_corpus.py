"""Semantic Studio corpus formats, adapted from its local dataset reader.

Archive members and browser paths are read as streams, never extracted.
"""
from contextlib import nullcontext
import csv
import gzip
import io
from pathlib import PurePosixPath
import re
import stat
import tarfile
import zipfile

MAX_UPLOAD = 25 * 1024**2
MAX_EXPANDED = 120 * 1024**2
MAX_MEMBER = 2 * 1024**2
MAX_MEMBERS = 25_000


def safe_path(name):
    parts = name.split("/")
    if (not name or "\\" in name or any(part in ("", ".", "..") for part in parts)
            or re.match(r"^[A-Za-z]:", name) or any(ord(c) < 32 for c in name)):
        raise ValueError("The archive contains an unsafe relative path.")
    return "/".join(parts)


def read_zip(raw, metadata=None):
    if len(raw) > MAX_UPLOAD:
        raise ValueError("ZIP exceeds the 25 MB upload limit.")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_MEMBERS or sum(i.file_size for i in entries) > MAX_EXPANDED:
                raise ValueError("Archive exceeds the entry count or expanded size limit.")
            seen = set()
            files = []
            for entry in entries:
                name = safe_path(entry.filename.rstrip("/") if entry.is_dir() else entry.filename)
                if name in seen or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                    raise ValueError("Archive contains duplicate paths, links, or encrypted items.")
                seen.add(name)
                if not entry.is_dir() and not name.startswith("__MACOSX/"):
                    files.append((name, entry.file_size, entry))
            return _read_documents(_archive_root(files), archive.open, metadata)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise ValueError("Could not read this ZIP archive.") from exc


def read_tgz(raw, metadata=None):
    """Read a bounded gzip tar dataset in memory; never extract its paths."""
    if len(raw) > MAX_UPLOAD:
        raise ValueError("TGZ exceeds the 25 MB upload limit.")
    # Allow room for TAR headers, alignment padding and the end marker.
    limit = MAX_EXPANDED + MAX_MEMBERS * 1024 + 10240
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            expanded = stream.read(limit + 1)
        if len(expanded) > limit:
            raise ValueError("Archive exceeds the expanded size limit.")
        with tarfile.open(fileobj=io.BytesIO(expanded), mode="r:") as archive:
            files, seen, total = [], set(), 0
            for index, entry in enumerate(archive):
                total += entry.size
                if index >= MAX_MEMBERS or total > MAX_EXPANDED or entry.size < 0:
                    raise ValueError("Archive exceeds the entry count or expanded size limit.")
                name = entry.name
                while name.startswith("./"):
                    name = name[2:]
                if entry.isdir() and name in {"", "."}:
                    continue
                name = safe_path(name.rstrip("/") if entry.isdir() else name)
                if (name in seen or getattr(entry, "sparse", None) is not None or
                        not (entry.isdir() or entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE))):
                    raise ValueError("Archive contains duplicate paths, links, or special items.")
                seen.add(name)
                if not entry.isdir() and not name.startswith("__MACOSX/"):
                    files.append((name, entry.size, entry))
            return _read_documents(_archive_root(files), archive.extractfile, metadata)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ValueError("Could not read this TGZ archive.") from exc



TEXT_SUFFIXES = {".txt", ".md", ".tex"}


def corpus_filename(name):
    return name.lower().endswith((".zip", ".tgz", ".tar.gz", ".txt", ".md", ".tex"))


def _visible_path(name):
    return not any(part.startswith(".") or part == "__MACOSX" for part in name.split("/"))


def _archive_root(files):
    # Finder often wraps a folder in its own name. Strip that wrapper only
    # when it contains the manifest, leaving real category folders intact.
    visible = [entry for entry in files if _visible_path(entry[0])]
    if visible and all("/" in name for name, _, _ in visible):
        prefix = visible[0][0].split("/", 1)[0] + "/"
        if all(name.startswith(prefix) for name, _, _ in visible) and any(
            name == prefix + "metadata.csv" for name, _, _ in visible
        ):
            return [(name[len(prefix):], size, pointer) for name, size, pointer in visible]
    return visible


def read_files(files, metadata=None):
    """Read relative paths and already-spooled browser uploads."""
    entries, seen, total = [], set(), 0
    for name, size, stream in files:
        name = safe_path(name)
        if name in seen:
            raise ValueError(f"Duplicate file path: {name}")
        seen.add(name)
        total += size
        if len(seen) > MAX_MEMBERS or total > MAX_EXPANDED:
            raise ValueError("Folder exceeds the file count or 120 MB size limit.")
        entries.append((name, size, stream))
    return _read_documents(entries, nullcontext, metadata)


def _read_metadata(text):
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or "path" not in reader.fieldnames:
        raise ValueError("Metadata CSV must have a path column with relative document paths.")
    metadata, warnings = {}, []
    for row in reader:
        if None in row:
            raise ValueError("Metadata CSV has more values than column names in a row.")
        path = safe_path((row.pop("path") or "").strip())
        if path in metadata:
            warnings.append(f"Duplicate metadata path ignored: {path}")
            continue
        values = {key: value.strip() for key, value in row.items() if value and value.strip()}
        if "split" in values:
            values["split"] = values["split"].lower()
            if values["split"] not in {"train", "test"}:
                warnings.append(f"Ignored invalid split for {path}")
                del values["split"]
        metadata[path] = values
    return metadata, warnings


def _decode(stream):
    data = stream.read(MAX_MEMBER + 1)
    if len(data) > MAX_MEMBER:
        raise ValueError("A document or metadata CSV exceeds the 2 MB per-file limit.")
    return data.decode("utf-8-sig")


def _read_documents(files, open_file, metadata_stream=None):
    docs, metadata, warnings = {}, {}, []
    if metadata_stream is not None:
        metadata, warnings = _read_metadata(_decode(metadata_stream))
    for name, size, pointer in files:
        if not _visible_path(name):
            continue
        is_csv = name == "metadata.csv"
        if is_csv and metadata_stream is not None:
            continue  # The explicitly selected CSV takes precedence.
        if not is_csv and PurePosixPath(name).suffix.lower() not in TEXT_SUFFIXES:
            continue
        if size > MAX_MEMBER:
            if is_csv:
                raise ValueError("metadata.csv exceeds the 2 MB per-file limit.")
            warnings.append(f"Skipped oversized document: {name}")
            continue
        try:
            with open_file(pointer) as stream:
                text = _decode(stream)
        except UnicodeError as exc:
            if is_csv:
                raise ValueError("metadata.csv must use UTF-8.") from exc
            warnings.append(f"Skipped non-UTF-8 document: {name}")
            continue
        if is_csv:
            metadata, extra = _read_metadata(text)
            warnings.extend(extra)
        elif text.strip():
            docs[name] = {"id": name, "text": text, "metadata": {"title": PurePosixPath(name).name}}
        else:
            warnings.append(f"Skipped empty document: {name}")
    if not docs:
        raise ValueError("No nonempty UTF-8 .txt, .md or .tex documents were found.")
    for path, values in metadata.items():
        if path in docs:
            docs[path]["metadata"].update(values)
        else:
            warnings.append(f"No document matches metadata path: {path}")
    return [docs[path] for path in sorted(docs)], warnings


def use_folder_labels(items):
    for item in items:
        path = PurePosixPath(item["id"])
        if path.parent.name:
            item["metadata"].setdefault("label", path.parent.name)
