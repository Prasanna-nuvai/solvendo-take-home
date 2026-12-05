"""Field normalisation for the company-register matcher (stdlib only)."""
import re
import unicodedata

# ---------------------------------------------------------------- names

# Word-level abbreviations seen in the data -> canonical word.
ABBREV = {
    "elec": "electronics", "electr": "electronics",
    "chem": "chemicals", "chems": "chemicals",
    "inds": "industries", "ind": "industries",
    "engg": "engineering", "eng": "engineering",
    "intl": "international", "int": "international",
    "bros": "brothers", "bro": "brothers",
    "tech": "technologies", "techs": "technologies",
    "pharma": "pharmaceuticals", "pharm": "pharmaceuticals",
    "mfg": "manufacturing", "natl": "national", "nat": "national",
    "grp": "group", "glob": "global", "svcs": "services",
    "import": "imports", "export": "exports",
    "&": "and", "infra": "infrastructure", "ent": "enterprises", "ents": "enterprises",
    "bors": "brothers", "borthers": "brothers", "intl": "international",
}

# Legal-form phrases (longest first) -> canonical code. Matched at the END of the name.
LEGAL_FORMS = [
    ("kabushiki kaisha", "KK"), ("kabushik kaisha", "KK"), ("kabushiki kaisa", "KK"), ("k k", "KK"), ("kk", "KK"),
    ("private limited", "PVTLTD"), ("private ltd", "PVTLTD"), ("pvt limited", "PVTLTD"),
    ("pvt ltd", "PVTLTD"), ("p ltd", "PVTLTD"), ("pvt", "PVTLTD"),
    ("pte limited", "PTELTD"), ("pte ltd", "PTELTD"), ("pet ltd", "PTELTD"), ("pte", "PTELTD"),
    ("co ltd", "COLTD"), ("company limited", "COLTD"), ("co limited", "COLTD"),
    ("aktiengesellschaft", "AG"), ("ag", "AG"),
    ("gmbh", "GMBH"),
    ("b v", "BV"), ("bv", "BV"), ("n v", "NV"), ("nv", "NV"),
    ("s a r l", "SARL"), ("sarl", "SARL"), ("s a", "SA"), ("sa", "SA"),
    ("ltda", "LTDA"),
    ("l l c", "LLC"), ("llc", "LLC"),
    ("fze", "FZE"),
    ("incorporated", "INC"), ("inc", "INC"),
    ("corporation", "CORP"), ("corp", "CORP"),
    ("p l c", "PLC"), ("plc", "PLC"),
    ("limited", "LTD"), ("ltd", "LTD"), ("liimted", "LTD"), ("limted", "LTD"),
]
# Forms that are interchangeable spellings of the same legal form in the data.
LEGAL_EQUIV = {"INC": "INC", "CORP": "INC"}  # treated as weakly compatible

# Legal form -> likely jurisdiction (used only to fill a missing jurisdiction).
LEGAL_JUR = {"KK": "JP", "PVTLTD": "IN", "PTELTD": "SG", "AG": "DE", "GMBH": "DE",
             "BV": "NL", "NV": "NL", "SARL": "FR", "LTDA": "BR", "FZE": "AE", "PLC": "GB"}

# Connector / filler words that the generator inserts between stem and industry.
CONNECTORS = {"and", "co", "sons", "group", "brothers", "exports", "imports", "overseas",
              "united", "global", "national", "allied", "international", "the"}


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _tokens(name):
    s = strip_accents(name or "").lower()
    s = s.replace("&", " & ")
    s = re.sub(r"\bo/s\b", " overseas ", s)
    s = re.sub(r"[.,'()\"/_-]", " ", s)
    toks = [t for t in s.split() if t]
    # Re-join dotted abbreviations: "g m b h" -> "gmbh", "p l c" -> "plc", "b v" -> "bv".
    merged, run = [], []
    for t in toks + [None]:
        if t is not None and len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            merged.append("".join(run))
            run = []
        if t is not None:
            merged.append(t)
    return [ABBREV.get(t, t) for t in merged]


# Long legal words that are often misspelt (Aktinegesellschaft, Liimted, Corporration).
_FUZZY_LEGAL_WORDS = ["aktiengesellschaft", "corporation", "incorporated", "limited", "kaisha"]


def _fix_legal_typo(tok):
    if tok in _FUZZY_LEGAL_WORDS or len(tok) < 5:
        return tok
    for w in _FUZZY_LEGAL_WORDS:
        if abs(len(w) - len(tok)) <= 2 and sorted(w) == sorted(tok):
            return w                       # transposition-only typo
        if abs(len(w) - len(tok)) <= 1 and _edit_le1(tok, w):
            return w
    return tok


def _edit_le1(a, b):
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    for i in range(len(b)):
        if a == b[:i] + b[i + 1:]:
            return True
    return False


def split_legal(name):
    """Return (core_tokens, legal_code) for a company name."""
    toks = _tokens(name)
    if toks:
        toks[-1] = _fix_legal_typo(toks[-1])
    joined = " " + " ".join(toks) + " "
    legal = ""
    for phrase, code in LEGAL_FORMS:
        if joined.endswith(" " + phrase + " "):
            legal = code
            joined = joined[: -(len(phrase) + 1)]
            break
    core = joined.split()
    # Japanese "Co Ltd" names: "X Trading Co Ltd" -> legal COLTD already removed.
    return core, legal


def name_fields(name):
    core, legal = split_legal(name)
    return {
        "core": core,
        "core_str": " ".join(core),
        "core_compact": "".join(core),          # robust to split/merged words
        "distinct": [t for t in core if t not in CONNECTORS],
        "legal": legal,
    }


# ---------------------------------------------------------------- dates

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def parse_date(s):
    """Return (year, set_of_possible_(y,m,d)) ; empty set when only the year is known.

    dd/mm/yyyy and mm/dd/yyyy both occur in the data, so an ambiguous slash date
    yields both readings. Returns (None, set()) when unknown.
    """
    s = (s or "").strip()
    if not s or s in {"-", "N/A"}:
        return None, set()
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return y, {(y, mo, d)}
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        a, b, y = map(int, m.groups())
        out = set()
        if a <= 12 and b <= 31:
            out.add((y, a, b))      # mm/dd
        if b <= 12 and a <= 31:
            out.add((y, b, a))      # dd/mm
        return y, out
    m = re.fullmatch(r"(\d{1,2}) ([A-Za-z]{3})[a-z]* (\d{4})", s)
    if m:
        d, mon, y = m.groups()
        mo = MONTHS.get(mon.lower())
        if mo:
            return int(y), {(int(y), mo, int(d))}
    m = re.fullmatch(r"(\d{4})", s)
    if m:
        return int(s), set()
    return None, set()


def date_relation(da, db):
    """'match' | 'year' | 'conflict' | 'unknown'."""
    (ya, fa), (yb, fb) = da, db
    if ya is None or yb is None:
        return "unknown"
    if ya != yb:
        return "conflict"
    if fa and fb:
        return "match" if fa & fb else "conflict"
    return "year"


# ---------------------------------------------------------------- places

def build_city_lookup(cities):
    """Map 3-letter upper-case abbreviations (e.g. MUN) to the full city name."""
    full = {c for c in cities
            if c and not (len(c) == 3 and c.isupper()) and not re.search(r"[\d,]", c)}
    lut = {}
    for c in full:
        lut.setdefault(strip_accents(c)[:3].upper(), set()).add(c)
    return {k: next(iter(v)) for k, v in lut.items() if len(v) == 1}


def norm_city(city, address, lut):
    c = (city or "").strip()
    if len(c) == 3 and c.isupper():
        c = lut.get(c, c)
    if "," in c:                              # an address typed into the city column
        c = c.rsplit(",", 1)[1].strip()
    if not c and address:
        c = address.rsplit(",", 1)[-1].strip()  # "96 Phase II, Lille" or just "Atlanta"
    return strip_accents(c).lower()


def norm_address(a):
    return re.sub(r"\s+", " ", strip_accents(a or "").lower()).strip()
