import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Tuple

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_PUNCT_RE = re.compile(r"[-.,/\\'\"()\[\]&:+!?;]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Common Mysuru locality / landmark abbreviations and spelling pairs used to enrich tokens
_MYSURU_SYNONYM_PATTERNS: Tuple[Tuple[re.Pattern[str], List[str]], ...] = (
    (re.compile(r"\bmysuru\b"), ["mysore"]),
    (re.compile(r"\bmysore\b"), ["mysuru"]),
    (re.compile(r"\bv\s*v\s+mohalla\b"), ["vv mohalla", "vani vilas mohalla", "vanivilas mohalla", "vani vilas"]),
    (re.compile(r"\bvani\s*vilas(?:\s+mohalla)?\b"), ["vv mohalla", "v v mohalla", "vanivilas mohalla", "vani vilas mohalla"]),
    (re.compile(r"\bk\s*r\s+circle\b"), ["kr circle", "krishna raja circle", "krishnaraja circle"]),
    (re.compile(r"\bkrishna\s*raja\b"), ["kr", "k r"]),
    (re.compile(r"\bkuvempunagar(?:a)?\b"), ["kuvempu nagar", "kuvempunagar", "kuvempunagara"]),
    (re.compile(r"\bkuvempu\s+nagar\b"), ["kuvempunagar", "kuvempunagara"]),
    (re.compile(r"\bvijayanagar(?:a)?\b"), ["vijaya nagar", "vijayanagar", "vijayanagara"]),
    (re.compile(r"\bvijaya\s+nagar\b"), ["vijayanagar", "vijayanagara"]),
    (re.compile(r"\bsaraswathipuram\b"), ["saraswathi puram", "sarasvatipuram", "saraswatipuram"]),
    (re.compile(r"\bsarasvatipuram\b"), ["saraswathipuram", "saraswathi puram"]),
    (re.compile(r"\bsaraswathi\s+puram\b"), ["saraswathipuram", "sarasvatipuram"]),
    (re.compile(r"\bjayalakshmipuram\b"), ["jayalakshmi puram"]),
    (re.compile(r"\bjayalakshmi\s+puram\b"), ["jayalakshmipuram"]),
    (re.compile(r"\bsiddarthanagar\b"), ["siddartha nagar", "siddharthanagar", "siddhartha nagar"]),
    (re.compile(r"\bsiddhartha\s*nagar\b"), ["siddarthanagar", "siddartha nagar"]),
    (re.compile(r"\bhebbal(?:u)?\b"), ["hebbal", "hebbalu"]),
    (re.compile(r"\bittigegud(?:u)?\b"), ["ittigegud", "ittigegudu"]),
    (re.compile(r"\bchamundipuram\b"), ["chamundi puram"]),
    (re.compile(r"\bbannimantap(?:a)?\b"), ["bannimantap", "bannimantapa"]),
    (re.compile(r"\brajarajeshwari\s+nagar\b"), ["rajarajeshwarinagar", "rr nagar"]),
    (re.compile(r"\bsubbarayanakere\b"), ["subbarayana kere"]),
    (re.compile(r"\bmaharaja\b"), ["maharajas"]),
    (re.compile(r"\bksrtc\b"), ["bus stand", "mysuru bus stand", "suburban bus stand"]),
    (re.compile(r"\b1st\b"), ["first", "i"]),
    (re.compile(r"\b2nd\b"), ["second", "ii"]),
    (re.compile(r"\b3rd\b"), ["third", "iii"]),
    (re.compile(r"\b4th\b"), ["fourth", "iv"]),
)


def strip_control_chars(text: str) -> str:
    """Removes ASCII control characters safely."""
    return _CONTROL_CHARS_RE.sub("", text or "")


def _fold_latin_accents_preserve_kannada(text: str) -> str:
    """Removes Latin combining diacritics without corrupting Kannada vowel signs."""
    out: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        # Preserve Kannada block (U+0C80..U+0CFF) intact
        if "\u0C80" <= ch <= "\u0CFF":
            out.append(ch)
            i += 1
            continue
        decomposed = unicodedata.normalize("NFKD", ch)
        for sub in decomposed:
            if unicodedata.category(sub) != "Mn":
                out.append(sub)
        i += 1
    return "".join(out)


def normalize_place_text(text: str) -> str:
    """Normalizes place names and user queries for accent-folded, case-insensitive matching."""
    cleaned = strip_control_chars(text).strip()
    if not cleaned:
        return ""
    folded = _fold_latin_accents_preserve_kannada(cleaned)
    no_punct = _PUNCT_RE.sub(" ", folded)
    collapsed = _MULTI_SPACE_RE.sub(" ", no_punct).strip().lower()
    return collapsed


def expand_mysuru_variants(
    primary_name: str,
    alt_names: Optional[Iterable[str]] = None,
    name_kn: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Generates normalized variant strings and searchable prefix tokens for indexing & scoring."""
    raw_names: List[str] = []
    if primary_name:
        raw_names.append(primary_name)
    if name_kn:
        raw_names.append(name_kn)
    if alt_names:
        raw_names.extend(n for n in alt_names if n)

    variants: List[str] = []
    seen_variants = set()

    def _add_variant(val: str) -> None:
        norm = normalize_place_text(val)
        if norm and norm not in seen_variants:
            seen_variants.add(norm)
            variants.append(norm)

    for raw in raw_names:
        _add_variant(raw)
        # Collapsed space variant helps compound words like Kuvempunagar / Subbarayanakere
        norm = normalize_place_text(raw)
        if " " in norm and all(ord(c) < 128 for c in norm):
            compact = norm.replace(" ", "")
            if len(compact) >= 5 and compact not in seen_variants:
                seen_variants.add(compact)
                variants.append(compact)

    # Apply Mysuru domain synonym patterns to every collected variant
    base_snapshot = list(variants)
    for base in base_snapshot:
        for pattern, replacements in _MYSURU_SYNONYM_PATTERNS:
            if pattern.search(base):
                for repl in replacements:
                    expanded = pattern.sub(repl, base)
                    _add_variant(expanded)

    tokens: List[str] = []
    seen_tokens = set()
    for var in variants:
        for tok in var.split(" "):
            if tok and tok not in seen_tokens:
                seen_tokens.add(tok)
                tokens.append(tok)
        # Also include full multi-word prefix key without spaces for Latin compound queries
        if " " in var and all(ord(c) < 128 for c in var):
            joined = var.replace(" ", "")
            if joined not in seen_tokens:
                seen_tokens.add(joined)
                tokens.append(joined)

    return variants, tokens


def classify_osm_feature(tags: Dict[str, str]) -> Tuple[str, int]:
    """Maps OSM tags to Go-24 place type and ranking priority weight."""
    place = (tags.get("place") or "").lower()
    highway = (tags.get("highway") or "").lower()
    amenity = (tags.get("amenity") or "").lower()
    railway = (tags.get("railway") or "").lower()
    tourism = (tags.get("tourism") or "").lower()
    historic = (tags.get("historic") or "").lower()
    leisure = (tags.get("leisure") or "").lower()
    shop = (tags.get("shop") or "").lower()
    landuse = (tags.get("landuse") or "").lower()
    office = (tags.get("office") or "").lower()

    if place in {"suburb", "neighbourhood", "quarter", "city_block"}:
        return "locality", 100
    if place in {"village", "town", "locality", "hamlet"}:
        return "locality", 90
    if railway in {"station", "halt"}:
        return "railway_station", 95
    if amenity == "bus_station" or tags.get("public_transport") == "station":
        return "bus_stop", 88
    if highway == "bus_stop":
        return "bus_stop", 78
    if amenity in {"hospital", "clinic"} or tags.get("healthcare") == "hospital":
        return "hospital", 90 if amenity == "hospital" else 78
    if amenity in {"university", "college", "school"}:
        return "school", 86 if amenity in {"university", "college"} else 76
    if amenity == "marketplace" or shop == "mall" or landuse == "retail":
        return "market", 85
    if amenity == "place_of_worship":
        return "temple", 75
    if leisure in {"park", "garden"}:
        return "park", 78
    if tourism in {"attraction", "museum", "zoo", "viewpoint"} or historic in {"palace", "monument", "memorial"}:
        return "landmark", 94
    if amenity in {"police", "fire_station", "townhall", "post_office", "library"} or office == "government":
        return "landmark", 82
    if highway:
        name_l = (tags.get("name") or "").lower()
        if "circle" in name_l or tags.get("junction") == "roundabout":
            return "landmark", 84
        if highway in {"trunk", "primary", "secondary"}:
            return "road", 70
        return "road", 55
    if landuse in {"residential", "commercial"}:
        return "locality", 75
    return "landmark", 60
