"""Normalization for names/addresses: Latin form, phonetic skeleton, address form."""
import re

from unidecode import unidecode

RE_INDIC = re.compile(r"[ऀ-෿]+")
RE_NONALNUM = re.compile(r"[^a-z0-9]+")
RE_ID = re.compile(r"\(?\bid\s*[:#]?\s*\d+\)?")
RE_DOMAIN = re.compile(r"\b(?:https?|www)\b|\.(?:com|net|org|co|in|fr|biz|info|us)\b")
RE_MS = re.compile(r"\bm\s*/\s*s\b\.?")
RE_NA = re.compile(r"\bn\s*/\s*a\b|\bnull\b|\bnone\b|\bnan\b")
RE_REP = re.compile(r"(.)\1+")
RE_VOWEL = re.compile(r"[aeiouyh]")

LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t"})

NAME_STOP = {
    "inc", "incorporated", "llc", "ltd", "limited", "pvt", "private", "corp", "corporation",
    "co", "company", "llp", "pllc", "plc", "lp", "the", "sarl", "sas", "sasu", "sa", "eurl",
    "sci", "snc", "cie", "gmbh", "li", "pra", "praa", "mr", "mrs", "dr", "smt",
}

DIGRAPHS = [("ph", "f"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("dh", "d"), ("th", "t"),
            ("sh", "s"), ("ch", "c"), ("ck", "k"), ("jh", "j")]
SKEL_TR = str.maketrans({"q": "k", "c": "k", "z": "s", "j": "s", "x": "s", "v": "b", "w": "b"})
SKEL_STOP = {"prbt", "pbt", "prbr", "lmtd", "lmt", "lmrd", "ltd", "llp", "lp", "nk", "lk", "krp",
             "krprtn", "nkrprtd", "kmpn", "pr", "srl", "ss", "sa", "rl", "td"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md", "massachusetts": "ma",
    "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo", "montana": "mt",
    "nebraska": "ne", "nevada": "nv", "ohio": "oh", "oklahoma": "ok", "oregon": "or",
    "pennsylvania": "pa", "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt",
    "virginia": "va", "washington": "wa", "wisconsin": "wi", "wyoming": "wy",
}
US_STATES_2W = {
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny",
    "north carolina": "nc", "north dakota": "nd", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "west virginia": "wv", "district of columbia": "dc",
}
RE_STATE2 = re.compile(r"\b(" + "|".join(US_STATES_2W) + r")\b")

ADDR_MAP = {
    "street": "st", "saint": "st", "str": "st", "road": "rd", "drive": "dr", "avenue": "ave",
    "av": "ave", "boulevard": "blvd", "bd": "blvd", "bld": "blvd", "lane": "ln", "court": "ct",
    "place": "pl", "parkway": "pkwy", "highway": "hwy", "circle": "cir", "terrace": "ter",
    "north": "n", "south": "s", "east": "e", "west": "w", "floor": "fl", "first": "1st",
    "second": "2nd", "third": "3rd", "r": "rue", "allee": "all", "chemin": "ch", "route": "rte",
    "square": "sq", "trail": "trl", "way": "wy", "building": "bldg", "marg": "rd",
    **US_STATES,
}
ADDR_STOP = {"unit", "suite", "ste", "apt", "apartment", "no", "nos", "number", "cdp", "city",
             "township", "townsip", "town", "village", "door", "dno", "plot", "flat", "shop"}


def to_ascii(s: str) -> str:
    """Transliterate non-ASCII text (accents, Indic scripts) to ASCII."""
    return s if s.isascii() else unidecode(s)


def norm_name(s) -> str:
    """Normalize a business name: ASCII, lowercase, strip ids/domains/legal forms, fix look-alike digits."""
    if not isinstance(s, str):
        return ""
    s = to_ascii(s).lower()
    s = RE_ID.sub(" ", s)
    s = RE_MS.sub(" ", s)
    s = RE_DOMAIN.sub(" ", s)
    s = s.replace("&", " and ").replace("@", " at ")
    s = RE_NONALNUM.sub(" ", s)
    out = []
    for t in s.split():
        if not (t.isalpha() or t.isdigit()):
            t = t.translate(LEET)
        if t in NAME_STOP or (out and out[-1] == t) or (len(t) > 5 and skel_token(t) in SKEL_STOP):
            continue
        out.append(t)
    return " ".join(out)


def skel_token(t: str) -> str:
    """Phonetic skeleton of one token: merge digraphs and similar sounds, drop vowels, collapse repeats."""
    for a, b in DIGRAPHS:
        t = t.replace(a, b)
    t = RE_VOWEL.sub("", t.translate(SKEL_TR))
    return RE_REP.sub(r"\1", t)


def skeleton(name_n: str) -> str:
    """Phonetic skeleton of a normalized name (script- and spelling-independent key)."""
    out = []
    for t in name_n.split():
        k = skel_token(t)
        if len(k) < 2 or k in SKEL_STOP or (out and out[-1] == k):
            continue
        out.append(k)
    return " ".join(out)


def norm_addr(s) -> str:
    """Normalize an address: drop Indic-script state names, canonical abbreviations, strip leading zeros."""
    if not isinstance(s, str):
        return ""
    s = to_ascii(RE_INDIC.sub(" ", s)).lower()
    s = RE_NA.sub(" ", s).replace("&", " and ")
    s = RE_NONALNUM.sub(" ", s)
    s = RE_STATE2.sub(lambda m: US_STATES_2W[m.group(1)], s)
    out = []
    for t in s.split():
        if t.isdigit():
            t = t.lstrip("0") or "0"
        t = ADDR_MAP.get(t, t)
        if t in ADDR_STOP or (out and out[-1] == t):
            continue
        out.append(t)
    return " ".join(out)


def normalize_rows(rows):
    """rows: list of (name, address) -> list of (name_n, name_k, addr_n)."""
    res = []
    for name, addr in rows:
        n = norm_name(name)
        res.append((n, skeleton(n), norm_addr(addr)))
    return res
