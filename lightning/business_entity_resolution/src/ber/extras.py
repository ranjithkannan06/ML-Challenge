"""Record-level signals from the RAW business name that normalization removes (v3).

- legal form class (Pvt Ltd vs Ltd vs LLP vs Inc ...): decoys often differ from the reference only in legal form
- name flags: id suffix ("- 1913598447"), web domain, leading '#', brackets, ALL CAPS, Indic script, leet digits
"""
import re

from unidecode import unidecode

from .text import skel_token

LEGAL = ["", "pvtltd", "ltd", "llp", "llc", "pllc", "inc", "corp", "lp", "plc", "co",
         "sarl", "sas", "sasu", "eurl", "sa", "sci", "snc", "gmbh"]
LEGAL_CODE = {k: i for i, k in enumerate(LEGAL)}
PRIVATE = {"pvt", "private", "prv", "pra", "praa", "priv"}
LIMITED = {"ltd", "limited", "li", "lim", "ld"}
SIMPLE = {"llp": "llp", "pllc": "pllc", "llc": "llc", "plc": "plc", "lp": "lp", "inc": "inc",
          "incorporated": "inc", "corp": "corp", "corporation": "corp", "co": "co", "company": "co",
          "sarl": "sarl", "sas": "sas", "sasu": "sasu", "eurl": "eurl", "sa": "sa", "sci": "sci", "snc": "snc",
          "gmbh": "gmbh"}
ORDER = ["pllc", "llp", "llc", "plc", "lp", "inc", "corp", "sasu", "sarl", "sas", "eurl", "sci", "snc", "gmbh",
         "sa", "co"]

RE_INDIC = re.compile(r"[ऀ-෿]")
RE_IDSUF = re.compile(r"\d{7,}")
RE_DOMAIN = re.compile(r"www\.|\.(?:com|net|org|in|co|biz|info|us|fr)\b", re.I)
RE_BRACKET = re.compile(r"[()\[\]{}]")
RE_LEET = re.compile(r"[a-z][0-9][a-z]|\b[0-9][a-z]{3,}", re.I)
RE_TOK = re.compile(r"[a-z0-9]+")

FLAG_BITS = {"idsuf": 1, "domain": 2, "hash": 4, "bracket": 8, "upper": 16, "script": 32, "leet": 64}


def legal_form(raw) -> int:
    """Legal-form class code of a raw business name (0 = none found)."""
    if not isinstance(raw, str) or not raw:
        return 0
    s = (raw if raw.isascii() else unidecode(raw)).lower().replace(".", "")
    toks = RE_TOK.findall(s)
    if not toks:
        return 0
    skel = {skel_token(t) for t in toks if len(t) > 5}
    priv = any(t in PRIVATE for t in toks) or bool(skel & {"prbt", "prbr"})
    lim = any(t in LIMITED for t in toks) or bool(skel & {"lmtd", "lmt", "lmrd"})
    if priv:
        return LEGAL_CODE["pvtltd"]
    found = {SIMPLE[t] for t in toks[1:] if t in SIMPLE}  # first token is never a legal form
    for k in ORDER:
        if k in found:
            return LEGAL_CODE[k]
    return LEGAL_CODE["ltd"] if lim else 0


def name_flags(raw) -> int:
    """Bit flags of surface patterns in a raw business name."""
    if not isinstance(raw, str) or not raw:
        return 0
    f = 0
    if RE_IDSUF.search(raw):
        f |= FLAG_BITS["idsuf"]
    if RE_DOMAIN.search(raw):
        f |= FLAG_BITS["domain"]
    if raw.lstrip().startswith("#"):
        f |= FLAG_BITS["hash"]
    if RE_BRACKET.search(raw):
        f |= FLAG_BITS["bracket"]
    letters = [c for c in raw if c.isascii() and c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        f |= FLAG_BITS["upper"]
    if RE_INDIC.search(raw):
        f |= FLAG_BITS["script"]
    if RE_LEET.search(raw):
        f |= FLAG_BITS["leet"]
    return f


def extras_rows(names):
    """Worker task: list of raw names -> list of (legal form code, flags)."""
    return [(legal_form(n), name_flags(n)) for n in names]
