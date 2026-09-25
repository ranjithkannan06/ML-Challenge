"""
Comprehensive Text and Entity Normalization Module.
Provides high-performance normalization for business names and addresses across
US, India, and France domains.
Handles legal entity suffixes, multilingual scripts (Devanagari/accents),
symbols, abbreviations, and structural address tokens.
"""

from typing import List, Optional, Set, Tuple
import re
import string
from unidecode import unidecode


# Multi-jurisdiction legal entity suffix patterns (US, India, France, International)
LEGAL_SUFFIXES = [
    r"\bprivate\s+limited\b",
    r"\bpvt\s+ltd\b",
    r"\bpvt\.\s*ltd\b",
    r"\bpvt\b",
    r"\bpraivet\s+limited\b",
    r"\bpraaivett\s+limittedd?\b",
    r"\blimittedd?\b",
    r"\bkampanii\b",
    r"\bkaarporezan\b",
    r"\bincorporated\b",
    r"\bcorporation\b",
    r"\binc\b",
    r"\bcorp\b",
    r"\bllc\b",
    r"\bl\.l\.c\b",
    r"\bltd\b",
    r"\blimited\b",
    r"\bsarl\b",
    r"\bs\.a\.r\.l\b",
    r"\bsas\b",
    r"\bs\.a\.s\b",
    r"\bsa\b",
    r"\bs\.a\b",
    r"\bgmbh\b",
    r"\beurl\b",
    r"\bplc\b",
    r"\bllp\b",
    r"\bl\.l\.p\b",
    r"\bco\b",
    r"\bcompany\b",
    r"\bcie\b",
    r"\bholdings?\b",
    r"\benterprises?\b",
    r"\bindustries\b",
    r"\bservices?\b",
]

RE_LEGAL_SUFFIXES = re.compile(r"|".join(LEGAL_SUFFIXES), re.IGNORECASE)
RE_PUNCTUATION = re.compile(r"[" + re.escape(string.punctuation) + r"]")
RE_WHITESPACE = re.compile(r"\s+")
RE_DIGITS = re.compile(r"\b\d+\b")

# Address abbreviations mapping
ADDRESS_ABBR = {
    r"\brd\b": "road",
    r"\bst\b": "street",
    r"\bave\b": "avenue",
    r"\bblvd\b": "boulevard",
    r"\bdr\b": "drive",
    r"\bln\b": "lane",
    r"\bct\b": "court",
    r"\bpl\b": "place",
    r"\bpkwy\b": "parkway",
    r"\bhwy\b": "highway",
    r"\bste\b": "suite",
    r"\bapt\b": "apartment",
    r"\bfl\b": "floor",
    r"\bbldg\b": "building",
    r"\br\.\b": "rue",
    r"\brue\b": "rue",
    r"\bav\.\b": "avenue",
    r"\bbv\b": "boulevard",
    r"\bdist\b": "district",
    r"\btq\b": "taluk",
}


def collapse_repeated_characters(text: str) -> str:
    """
    Collapse repeated identical consecutive characters (e.g. 'raam' -> 'ram', 'maarkettiing' -> 'marketing').
    Particularly effective for transliterated Hindi/Sanskrit terms where long vowels and retroflex
    consonants are transliterated with duplicate ASCII letters.
    """
    return re.sub(r"([a-z])\1+", r"\1", text)


def normalize_business_name(
    name: Optional[str],
    strip_legal: bool = True,
    sort_tokens: bool = False,
    collapse_repeated: bool = False
) -> str:
    """
    Standardize business name:
    1. Transliterate Unicode/Devanagari/accents to ASCII via unidecode.
    2. Lowercase and replace '&' with 'and'.
    3. Strip common legal suffixes (Inc, LLC, Pvt Ltd, Sarl, praaivett limittedd, etc.) BEFORE collapsing.
    4. Remove punctuation.
    5. Optionally collapse repeated consecutive characters.
    6. Normalize whitespace and optionally sort tokens.
    """
    if not name or not isinstance(name, str):
        return ""

    # Transliterate Unicode scripts (Devanagari, French accents) to Latin/ASCII
    text = unidecode(name).lower()

    # Standardize ampersands and symbols
    text = text.replace("&", " and ")
    text = text.replace("@", " at ")

    # Strip legal entity suffixes BEFORE collapsing (preserves 'LLC', 'SARL', etc.)
    if strip_legal:
        text = RE_LEGAL_SUFFIXES.sub(" ", text)

    # Remove punctuation
    text = RE_PUNCTUATION.sub(" ", text)

    # Optional repeated character collapse
    if collapse_repeated:
        text = collapse_repeated_characters(text)

    # Normalize whitespace
    tokens = text.split()
    if sort_tokens:
        tokens = sorted(tokens)

    return " ".join(tokens)


def normalize_address(address: Optional[str]) -> str:
    """
    Standardize business address:
    1. Transliterate Unicode/accents to ASCII.
    2. Lowercase and expand common street/locality abbreviations.
    3. Remove punctuation and compress whitespace.
    """
    if not address or not isinstance(address, str):
        return ""

    text = unidecode(address).lower()
    text = text.replace("&", " and ")

    for pattern, replacement in ADDRESS_ABBR.items():
        text = re.sub(pattern, replacement, text)

    text = RE_PUNCTUATION.sub(" ", text)
    tokens = text.split()
    return " ".join(tokens)


def extract_address_numbers(address: Optional[str]) -> Set[str]:
    """
    Extract all distinct numeric tokens (building numbers, PIN codes, postal codes)
    from an address for high-precision address matching.
    """
    if not address or not isinstance(address, str):
        return set()

    numbers = RE_DIGITS.findall(address)
    return set(numbers)


def extract_blocking_keys(
    name: str,
    address: str,
    country: str
) -> Tuple[str, str, str, str, str]:
    """
    Generate multiple robust blocking keys for an entity:
    - key_exact: (country, normalized_name)
    - key_sorted: (country, sorted_tokens_name)
    - key_collapsed: (country, collapsed_repeated_name)
    - key_prefix: (country, first_2_tokens)
    - key_number: (country, first_number + first_token)
    """
    norm_name = normalize_business_name(name, strip_legal=True, sort_tokens=False)
    sorted_name = normalize_business_name(name, strip_legal=True, sort_tokens=True)
    collapsed_name = collapse_repeated_characters(norm_name)
    c = country.strip()

    tokens = norm_name.split()
    prefix_key = " ".join(tokens[:2]) if len(tokens) >= 2 else (tokens[0] if tokens else "")

    numbers = extract_address_numbers(address)
    first_num = sorted(list(numbers))[0] if numbers else ""
    num_key = f"{first_num}_{tokens[0]}" if (first_num and tokens) else ""

    return (
        f"{c}|{norm_name}",
        f"{c}|{sorted_name}",
        f"{c}|{collapsed_name}",
        f"{c}|{prefix_key}",
        f"{c}|{num_key}"
    )
