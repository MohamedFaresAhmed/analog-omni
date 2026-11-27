"""Fail if any file in this repository contains a private model name.

The list of names is never stored here. Give it with one of:
  --names-file PATH             one name per line, '#' starts a comment
  OMNI_PRIVATE_NAMES_FILE=PATH  the same, as an environment variable
  OMNI_PRIVATE_NAMES="a,b c"    names separated by commas or white space (CI secret)

Names match as whole words, case-insensitively; letters, digits and '_' are
word characters. Both the working tree (tracked files and untracked files that
are not ignored) and the staged content in the index are scanned, file paths
included. Hits are reported by the name's line in the names file (or its
position in OMNI_PRIVATE_NAMES), not by the name, so the output is safe to
show in a public CI log; --show-names prints the names for local use.

In GitHub Actions (GITHUB_ACTIONS=true) the script also emits one ::error::
annotation per failure: the setup reason, or the path, line and entry number
of a hit. Annotations never contain a name, even with --show-names; a path
that contains a name is printed with the name replaced by <private name>.

Exit codes:
  0  clean
  1  a private name was found (the only reason for 1)
  2  setup error: no list or an empty list, an invalid entry, an unreadable
     names file, a git error, or invalid arguments
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

WORD = re.compile(r"[A-Za-z0-9_]+")
IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


class SetupError(Exception):
    """A reason the scan cannot be trusted; always exit 2."""


def escape_data(text):
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_property(text):
    return escape_data(text).replace(":", "%3A").replace(",", "%2C")


def annotate(message, path=None, line=None):
    """Emit one GitHub Actions error annotation; a no-op outside Actions."""
    if not IN_ACTIONS:
        return
    props = ["title=private-name guard"]
    if path is not None:
        props.append(f"file={escape_property(path)}")
        if line:
            props.append(f"line={line}")
    print(f"::error {','.join(props)}::{escape_data(message)}", flush=True)


def load_names(args):
    """Return [(label, name)], label being the line number or list position."""
    path = args.names_file or os.environ.get("OMNI_PRIVATE_NAMES_FILE")
    names = []
    if path:
        try:
            lines = Path(path).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise SetupError(f"cannot read the names file ({type(exc).__name__})") from None
        for number, line in enumerate(lines, 1):
            text = line.split("#", 1)[0].strip()
            if text:
                names.append((f"line {number}", text))
    elif os.environ.get("OMNI_PRIVATE_NAMES", "").strip():
        parts = re.split(r"[\s,]+", os.environ["OMNI_PRIVATE_NAMES"].strip())
        names = [(f"entry {i}", p) for i, p in enumerate(parts, 1) if p]
    if not names:
        raise SetupError("no name list given, or the list is empty "
                         "(set OMNI_PRIVATE_NAMES or pass --names-file); "
                         "refusing to report the repository clean")
    for label, name in names:
        if not WORD.fullmatch(name):
            raise SetupError(f"{label} of the name list is not a single word "
                             "(letters, digits and '_' only)")
    return names


def git(root, *argv, stdin=None):
    try:
        result = subprocess.run(["git", *argv], cwd=root, capture_output=True, input=stdin)
    except OSError as exc:
        raise SetupError(f"cannot run git ({type(exc).__name__})") from None
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise SetupError(f"git {argv[0]} failed: {detail[0] if detail else 'no message'}")
    return result.stdout


def working_tree(root):
    out = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for rel in sorted(set(p for p in out.decode("utf-8").split("\0") if p)):
        path = root / rel
        if path.is_file():
            yield rel, path.read_bytes()


def index(root):
    out = git(root, "ls-files", "-z", "--stage")
    entries = []
    for item in out.decode("utf-8").split("\0"):
        if item:
            meta, rel = item.split("\t", 1)
            mode, sha, _stage = meta.split()
            if mode != "160000":  # skip submodules
                entries.append((rel, sha))
    if not entries:
        return
    data = git(root, "cat-file", "--batch", stdin="".join(f"{sha}\n" for _, sha in entries).encode())
    pos = 0
    for rel, _sha in entries:
        header_end = data.index(b"\n", pos)
        size = int(data[pos:header_end].split()[2])
        start = header_end + 1
        yield rel, data[start:start + size]
        pos = start + size + 1


def scan(args):
    names = load_names(args)
    label_of = {name.lower(): label for label, name in names}
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(n) for n in sorted(label_of, key=len, reverse=True))
        + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )

    start = Path(args.root) if args.root else Path(__file__).resolve().parent
    root = Path(git(start, "rev-parse", "--show-toplevel").decode().strip())

    hits, scanned = [], 0
    for source, items in (("working tree", working_tree(root)), ("index", index(root))):
        for rel, data in items:
            scanned += 1
            for m in pattern.finditer(rel):
                hits.append((source, rel, 0, m.group(1)))
            text = data.decode("latin-1")
            for m in pattern.finditer(text):
                hits.append((source, rel, text.count("\n", 0, m.start()) + 1, m.group(1)))

    def safe(path):  # a path can itself contain a name: mask it before printing
        return path if args.show_names else pattern.sub("<private name>", path)

    annotated = set()
    for source, rel, line, word in hits:
        label = label_of[word.lower()]
        shown = safe(rel)
        where = f"{shown} (path)" if line == 0 else f"{shown}:{line}"
        what = word if args.show_names else f"name at {label}"
        print(f"PRIVATE NAME [{source}] {where}: {what}")
        if (rel, line, label) not in annotated:  # the same hit in tree and index: one annotation
            annotated.add((rel, line, label))
            masked = pattern.sub("<private name>", rel)  # annotations never carry a name
            place = "in the file path" if line == 0 else f"at {masked}:{line}"
            annotate(f"private name {place}: name at {label} of the list", masked, line)
    if hits:
        print(f"check_private_names: FAILED, {len(hits)} hit(s) in {scanned} scanned files "
              f"against {len(names)} names.")
        return 1
    print(f"check_private_names: clean, {scanned} files scanned (working tree and index) "
          f"against {len(names)} names.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--names-file", help="file with one private name per line")
    parser.add_argument("--root", help="repository root (default: this script's repository)")
    parser.add_argument("--show-names", action="store_true", help="print matched names (local use only)")
    args = parser.parse_args()  # invalid arguments exit 2 (argparse)
    try:
        return scan(args)
    except SetupError as exc:
        print(f"check_private_names: SETUP ERROR: {exc}", file=sys.stderr)
        annotate(f"setup error: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
