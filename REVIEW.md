# Solvendo take-home: deep review (prepared 5 Dec 2026, due Sun 6 Dec 23:59 IST)

> ⚠️ **The PDF is missing from this folder.** The email says file names, formats and
> **how each problem is scored** are in the PDF. Only the two zips were downloaded.
> Get the PDF before submitting. Everything below is inferred from the data files and the
> two `check_format.py` scripts. Re-check every assumption marked **[PDF?]**.

## What they're really testing

The email says it outright: *"the first answer a model gives you works, but is not good."*
Both problems have traps that a quick AI answer falls into. Your score depends on spotting
them, and the interview will be about **your reasoning** (they asked for your prompt history).

---

## Problem A: record linkage (register_a.csv ↔ register_b.csv)

**Deliverable:** `matches.csv`, two columns `A123456,B123456`, **no header**, no duplicates.
An A record may appear in several rows. **[PDF?]** for the metric. F1 or precision-weighted is likely.

### Facts found in the data
| Fact | Evidence |
|---|---|
| 50,000 records each; `sample_key.csv` labels 2,569 rows for ~2,500 A ids | 920 of them (~37%) have **no** B match |
| Matching is **not 1:1** | 66 A ids map to 2+ B, and some B map to 2+ A. Each register has internal duplicates |
| `registry_ref` is gold when both sides have it | `A38688445` ↔ `B38688445`: same digits, different prefix. 142/142 in the key, 0 collisions. Present on only ~28% of rows |
| Dates use **mixed formats, including ambiguous dd/mm vs mm/dd** | `01/09/1974` ↔ `9 Jan 1974` (US) but `01/09/1981` ↔ `1 Sep 1981` (EU). Also ISO, year-only, `-`, `N/A` |
| City abbreviations | `MUN`, `DUS`, `SIN`, `ROT`… plus addresses typed into the city field |
| Name noise | case, double spaces, `&`/`and`, legal-form variants (`Pte. Ltd.`, `PTE LTD`, `Pet. Ltd.`, `G.M.B.H.`, `Aktinegesellschaft`, `Liimted`), abbreviations (`Elec.`, `Chem.`, `Engg`, `O/S`, `Inds.`), typos (`Grantie`, `Txetiles`), merged/split words (`Globa lFasteners`), **truncation** (`Halyx Internatio`), blank names |
| **Renamed companies** (the main trap) | `lintel & co holdings n.v.` ↔ `Noryer Overseas Trading N.V.`. The names are totally different and the pair is linked only by registry ref / address / same incorporation date |
| **Decoys** (second trap) | Very similar names that are *different* companies (`Shantura` vs `Shantuna`, `Mahenzon` vs `Mahenust`). Name similarity alone over-matches |
| Jurisdiction sometimes contradicts the legal form | `Pinnacle Rubber Aktiengesellschaft` with jurisdiction `US` |

### Approach implemented (`problem_a/`)
1. `normalize.py`: canonical legal form, abbreviation expansion, dotted-acronym re-joining,
   legal-word typo repair, city abbreviation lookup **learned from the data**, date parsing
   that keeps *both* readings of ambiguous slash dates.
2. `features.py`: **blocking** keys (stem+industry word, each half typo-tolerant, 10-char
   prefix, registry ref, exact address, exact full date). Then pair features: name similarity
   (Levenshtein, transposition-aware), token Jaccard, legal form, jurisdiction, city, address,
   date match/conflict, registry ref match/conflict.
3. `match.py`: trigram prefilter → stdlib logistic regression trained on `sample_key.csv`
   → threshold picked by **5-fold cross-validated F1** → `matches.csv`. Many-to-many allowed.
   Pure standard library, so reviewers can run it anywhere.

### Results (5-fold cross-validation on sample_key, held-out A ids)
| | Precision | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|
| v1 | 0.987 | 0.928 | 0.957 | 1530 / 20 / 119 |
| v2 (+ `Infra`, `Ent.`, `Bors.`, `Kabushik Kaisha`) | **0.988** | **0.936** | **0.961** | 1543 / 19 / 106 |

- Blocking recall is 1587/1649 (96%). The 62 pairs it never sees are almost all renames with no shared ref/address/date. They are deliberately left out.
- The remaining FPs are mostly renamed-company guesses (same full date + city, different name) and near-name decoys (`Bharwan` vs `Bharan`).
- Output: 30,898 pairs covering 29,486 A records (59%, close to the 63% match rate in the key).
- Runtime is about 7 min in pure Python. Errors are listed in `problem_a/cv_errors.tsv`.
- Next improvements if there's time: a rename-specific rule (exact address AND exact date), and
  a per-A "best vs second-best" margin to suppress decoys.

### Talking points for the interview
- Why not 1:1 assignment (Hungarian): the key itself is many-to-many.
- Why I treat `registry_ref` as near-certain, and why I didn't stop there (only ~28% coverage).
- Ambiguous dates: never "guess" the format. Keep both readings, and count a conflict only when *no* reading agrees.
- Renames: unreachable by name. Recovered by hard evidence (ref/address/full date); the rest are
  deliberately left unmatched because matching them by city alone would destroy precision.
- Evaluate **on held-out folds**, never on the rows used to train. Report P/R/F1 and the error list.

---

## Problem B: 30 claims about treaties / international organisations (as of 2026-12-04)

**Deliverable:** `answers.json`, an array of `{claim_id, verdict ∈ supported|contradicted|unverifiable,
confidence ∈ [0.34, 1.0], primary_source, reasoning}`. `primary_source` is required (non-empty)
for supported/contradicted. **[PDF?]** for scoring. The 0.34 floor (= 1/3) strongly suggests
**calibration scoring** (Brier/log-loss): overconfidence on a wrong answer costs more than it gains.

### The traps (this is where a first-pass model answer fails)
| Trap type | Claims |
|---|---|
| **Stale numbers** (true in model training data, false in Dec 2026) | c-02 WTO 164 (now 166), c-10 US left Paris "once" (twice: 2020 and 27 Jan 2026), c-17 ATT 130 (118), c-26 TPNW 96 (75) |
| **Right number, wrong thing** | c-05 Rome Statute 137 = *signatories*, parties = 125; c-07 Tonga = 100th *country* to sign/join, but 75th *state party*; c-28 BBNJ 117 vs **145** signatories (signature closed Sep 2025) |
| **Right fact, wrong detail** | c-09 Art. 126 gives a *rule*, not the date; c-14 Finland 2023 but Sweden 2024; c-16 Tonga *acceded*, it did not sign + ratify; c-19 BBNJ is **120** days, not 60; c-21 Comoros was 165th, not 166th |
| **Post-cutoff 2026 events** | c-01 BBNJ in force 17 Jan 2026; Hungary *reversed* its ICC withdrawal (27 May 2026); Tonga TPNW 7 Jul 2026; TPNW first Review Conference 30 Nov–4 Dec 2026 |
| **Unverifiable by design** (secret/anonymous) | c-04, c-12, c-18, c-23, c-27, c-29. Answer "unverifiable" and don't invent a source |
| **Plain true (don't overthink)** | c-03, c-06, c-08, c-11, c-13, c-15, c-20, c-22, c-24, c-25, c-30 |

Draft answers are in `problem_b/answers.json` (built from `problem_b/build_answers.py`).
**Before sending, open each primary source yourself** and confirm it, especially c-05 (current ICC
party count), c-16 (Tonga accession vs signature), c-18 and c-09 (lowest-confidence calls).

---

## Submission checklist
- [ ] Get the PDF; confirm exact file names / folder layout / scoring, and adjust
- [ ] `python3 problem_a/data/check_format.py problem_a/matches.csv` → OK
- [ ] `python3 problem_b/check_format.py problem_b/answers.json problem_b/claims.json` → OK
- [ ] Short write-up (approach, results, known weaknesses) for each problem
- [ ] **Prompt history, untidy, exactly as is**: export this session (they explicitly want it)
- [ ] Code runs with plain `python3`, no installs
- [ ] Email hr@solvendo.io **before** Sunday 23:59 IST
