"""Load registers, generate candidate pairs (blocking) and compute pair features."""
import csv
from collections import defaultdict

from normalize import (LEGAL_JUR, build_city_lookup, date_relation, name_fields,
                       norm_address, norm_city, parse_date)


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prepare(rows, lut):
    out = {}
    for r in rows:
        nf = name_fields(r["name"])
        jur = r["jurisdiction"].strip().upper() or LEGAL_JUR.get(nf["legal"], "")
        ref = r["registry_ref"].strip()
        out[r["record_id"]] = {
            "id": r["record_id"], "raw": r, **nf,
            "jur": jur, "jur_given": bool(r["jurisdiction"].strip()),
            "city": norm_city(r["city"], r["address_line"], lut),
            "addr": _addr(r),
            "date": parse_date(r["incorporated"]),
            "ref": ref[1:] if ref else "",
        }
    return out


def _addr(r):
    a = r["address_line"].strip()
    if not a and "," in r["city"]:
        a = r["city"]                      # address typed into the city column
    if "," not in a:
        return ""                          # just a city name, not an address
    return norm_address(a)


# ------------------------------------------------------------------ string similarity

def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lev_ratio(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def osa_distance(a, b):
    """Optimal-string-alignment distance: a transposition (Grantie/Granite) costs 1."""
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


# ------------------------------------------------------------------ blocking

def block_keys(r):
    """Cheap keys; a true pair should share at least one of them despite typos."""
    keys = set()
    d = r["distinct"]
    if d:
        stem, last = d[0], d[-1]
        # Stem + industry word, each half tolerant to a typo in the other half.
        keys.add(("sL3", stem, last[:3]))
        keys.add(("sLe", stem, last[-3:]))
        keys.add(("S4l", stem[:4], last))
        keys.add(("Sel", stem[-4:], stem[:1], last))
        keys.add(("skel", stem[:2] + stem[-2:], len(stem), last[:3]))
        if not r["legal"] or len(d) == 1:
            keys.add(("stem", stem))                   # truncated / very short names
    c = r["core_compact"]
    if len(c) >= 10:
        keys.add(("pre", c[:10]))                      # survives merged / split words
    if r["ref"]:
        keys.add(("ref", r["ref"]))
    if r["addr"]:
        keys.add(("addr", r["addr"]))
    for f in r["date"][1]:
        keys.add(("date", f))                          # renamed companies: same full date
    return keys


def candidate_pairs(A, B, max_block=400):
    index = defaultdict(list)
    for bid, b in B.items():
        for k in block_keys(b):
            index[k].append(bid)
    pairs = set()
    for aid, a in A.items():
        for k in block_keys(a):
            ids = index.get(k)
            if ids and (len(ids) <= max_block or k[0] == "ref"):
                for bid in ids:
                    pairs.add((aid, bid))
    return pairs


# ------------------------------------------------------------------ features

FEATURES = [
    "bias", "name_sim", "name_exact", "core_osa1", "tok_jacc", "stem_eq", "stem_sim",
    "legal_eq", "legal_conflict", "jur_eq", "jur_conflict", "city_eq", "city_conflict",
    "addr_eq", "addr_conflict", "date_match", "date_year", "date_conflict",
    "ref_eq", "ref_conflict", "name_missing", "evidence_n",
]


def pair_features(a, b):
    f = dict.fromkeys(FEATURES, 0.0)
    f["bias"] = 1.0
    ca, cb = a["core_compact"], b["core_compact"]
    if not ca or not cb:
        f["name_missing"] = 1.0
    else:
        f["name_sim"] = lev_ratio(ca, cb)
        f["name_exact"] = float(ca == cb)
        f["core_osa1"] = float(ca != cb and osa_distance(ca, cb) <= 1)
        da, db = set(a["distinct"]), set(b["distinct"])
        if da or db:
            f["tok_jacc"] = len(da & db) / len(da | db)
        if a["distinct"] and b["distinct"]:
            sa, sb = a["distinct"][0], b["distinct"][0]
            f["stem_eq"] = float(sa == sb)
            f["stem_sim"] = lev_ratio(sa, sb)
    if a["legal"] and b["legal"]:
        f["legal_eq"] = float(a["legal"] == b["legal"])
        f["legal_conflict"] = 1.0 - f["legal_eq"]
    if a["jur"] and b["jur"]:
        f["jur_eq"] = float(a["jur"] == b["jur"])
        f["jur_conflict"] = 1.0 - f["jur_eq"]
    if a["city"] and b["city"]:
        f["city_eq"] = float(a["city"] == b["city"])
        f["city_conflict"] = 1.0 - f["city_eq"]
    if a["addr"] and b["addr"]:
        f["addr_eq"] = float(a["addr"] == b["addr"])
        f["addr_conflict"] = 1.0 - f["addr_eq"]
    rel = date_relation(a["date"], b["date"])
    f["date_match"] = float(rel == "match")
    f["date_year"] = float(rel == "year")
    f["date_conflict"] = float(rel == "conflict")
    if a["ref"] and b["ref"]:
        f["ref_eq"] = float(a["ref"] == b["ref"])
        f["ref_conflict"] = 1.0 - f["ref_eq"]
    f["evidence_n"] = (f["addr_eq"] + f["date_match"] + f["ref_eq"] + f["city_eq"]) / 4
    return f
