"""Reader for Spectre PSF ASCII result files (``-format psfascii``).

Standard library only. Handles the HEADER, TYPE, SWEEP, TRACE and VALUE sections of
unswept files (operating points, info) and swept files (dc, ac, noise sweeps), including
struct types. Anything it does not recognise raises PsfError naming the file and token, so
a format surprise shows up as an error, never as a wrong number. TRACE groups are not
handled yet.
"""
from __future__ import annotations

import re
from pathlib import Path

TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([()])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan))(?=[\s()]|$)|([^\s()"]+)',
                   re.IGNORECASE)
SECTIONS = {"HEADER", "TYPE", "SWEEP", "TRACE", "VALUE", "END"}


class PsfError(Exception):
    pass


def tokens(text):
    out = []
    for m in TOKEN.finditer(text):
        if m.group(1) is not None:
            out.append(("str", m.group(1)))
        elif m.group(2):
            out.append((m.group(2), m.group(2)))
        elif m.group(3):
            out.append(("num", float(m.group(3))))
        else:
            out.append(("word", m.group(4)))
    return out


class Reader:
    def __init__(self, path):
        self.path = path
        self.t = tokens(Path(path).read_text(encoding="latin-1"))
        self.i = 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else ("eof", None)

    def take(self, kind=None):
        tok = self.peek()
        if kind and tok[0] != kind:
            raise PsfError(f"{self.path}: expected {kind}, got {tok} at token {self.i}")
        self.i += 1
        return tok

    def at_section(self):
        k, v = self.peek()
        return k == "word" and v in SECTIONS

    def skip_group(self):
        """Skip a balanced ( ... ) group."""
        self.take("(")
        depth = 1
        while depth:
            k, _ = self.take()
            if k == "eof":
                raise PsfError(f"{self.path}: unbalanced parentheses")
            depth += {"(": 1, ")": -1}.get(k, 0)

    def prop(self):
        """Read PROP( "key" value ... ) into a dict, if one follows."""
        if self.peek() != ("word", "PROP"):
            return {}
        self.take()
        self.take("(")
        props = {}
        while self.peek()[0] != ")":
            key = self.take("str")[1]
            props[key] = self.value()
        self.take(")")
        return props

    def typespec(self):
        k, v = self.peek()
        if (k, v) == ("word", "STRUCT"):
            self.take()
            self.take("(")
            members = []
            while self.peek()[0] != ")":
                name = self.take("str")[1]
                members.append((name, self.typespec()))
            self.take(")")
            props = self.prop()
            return {"kind": "struct", "members": members, "props": props}
        words = []
        while self.peek()[0] == "word" and self.peek()[1] != "PROP" and not self.at_section():
            words.append(self.take()[1])
        if self.peek()[0] == "(":          # e.g. ARRAY ( * )
            self.skip_group()
        if not words:
            raise PsfError(f"{self.path}: no type at token {self.i}: {self.peek()}")
        return {"kind": words[0], "props": self.prop()}

    def value(self):
        k, v = self.peek()
        if k in ("num", "str"):
            self.take()
            return v
        if k == "(":
            self.take()
            items = []
            while self.peek()[0] != ")":
                items.append(self.value())
            self.take(")")
            return items
        if k == "word" and v.lower() in ("inf", "nan", "-inf", "+inf"):
            self.take()
            return float(v)
        raise PsfError(f"{self.path}: unexpected value token {self.peek()} at token {self.i}")


def read_psf(path) -> dict:
    """Return {"header", "types", "sweep", "traces", "values"}.

    Unswept file: values = {name: value}, struct values as {member: value}.
    Swept file:   values = {name: [value per sweep point]}, sweep = the sweep variable's name.
    """
    r = Reader(path)
    out = {"header": {}, "types": {}, "sweep": None, "traces": [], "values": {}}
    while True:
        k, v = r.take()
        if k == "eof":
            raise PsfError(f"{path}: no END")
        if k != "word" or v not in SECTIONS:
            raise PsfError(f"{path}: expected a section keyword, got {(k, v)} at token {r.i - 1}")
        if v == "END":
            break
        if v == "HEADER":
            while not r.at_section():
                key = r.take("str")[1]
                out["header"][key] = r.value()
        elif v == "TYPE":
            while not r.at_section():
                name = r.take("str")[1]
                out["types"][name] = r.typespec()
        elif v == "SWEEP":
            while not r.at_section():
                name = r.take("str")[1]
                r.take("str")                 # its type
                r.prop()
                out["sweep"] = name
        elif v == "TRACE":
            while not r.at_section():
                if r.peek() == ("word", "GROUP"):
                    raise PsfError(f"{path}: TRACE groups are not handled")
                name = r.take("str")[1]
                tname = r.take("str")[1]
                r.prop()
                out["traces"].append((name, tname))
        elif v == "VALUE":
            if out["sweep"] is None:
                while not r.at_section():
                    name = r.take("str")[1]
                    # "name" "type" value: the second string is a type only if TYPE declared it.
                    tname = r.take("str")[1] if r.peek()[0] == "str" and r.peek()[1] in out["types"] else None
                    val = r.value()
                    r.prop()
                    t = out["types"].get(tname) if tname else None
                    if t and t["kind"] == "struct":
                        names = [m[0] for m in t["members"]]
                        if not isinstance(val, list) or len(val) != len(names):
                            raise PsfError(f"{path}: {name}: {len(names)} members, got {val!r:.80}")
                        val = dict(zip(names, val))
                    out["values"][name] = val
            else:
                names = {out["sweep"]} | {n for n, _ in out["traces"]}
                while not r.at_section():
                    name = r.take("str")[1]
                    if name not in names:
                        raise PsfError(f"{path}: value for unknown trace {name!r}")
                    val = r.value()
                    if isinstance(val, list) and len(val) == 2 and all(isinstance(x, float) for x in val):
                        val = complex(val[0], val[1])
                    out["values"].setdefault(name, []).append(val)
                    r.prop()
    return out
