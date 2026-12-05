# Solvendo Take-Home: Entity Resolution & Claim Verification

> **TL;DR**
> - **Problem A (record linkage):** a pure-Python pipeline that matches 50,000 × 50,000 messy company records. It reaches **F1 0.961** (precision 0.988, recall 0.936) under 5-fold cross-validation on held-out records. There are no dependencies, and a full run takes about 7 minutes.
> - **Problem B (claim verification):** 30 claims checked against primary sources as of 2026-12-04. Confidences are calibrated, and every verdict has a source and a stated reason. 6 claims are deliberately marked *unverifiable*.
> - **The common thread:** both problems are built so that the *first plausible answer* is wrong. My work was mostly about **finding the traps with evidence**, then designing so the system cannot fall into them.

---

## Contents
1. [How I approached it](#1-how-i-approached-it)
2. [Problem A: Record Linkage](#2-problem-a-record-linkage)
   - [2.1 The problem in one paragraph](#21-the-problem-in-one-paragraph)
   - [2.2 Main issues found in the data, and how I found them](#22-main-issues-found-in-the-data-and-how-i-found-them)
   - [2.3 Architecture](#23-architecture)
   - [2.4 Fix for each issue](#24-fix-for-each-issue)
   - [2.5 Evaluation methodology](#25-evaluation-methodology)
   - [2.6 Results](#26-results)
   - [2.7 Error analysis](#27-error-analysis)
   - [2.8 Approaches considered and rejected](#28-approaches-considered-and-rejected)
   - [2.9 Known limitations & next steps](#29-known-limitations--next-steps)
3. [Problem B: Claim Verification](#3-problem-b-claim-verification)
4. [Engineering decisions](#4-engineering-decisions)
5. [How to run](#5-how-to-run)
6. [Repository layout](#6-repository-layout)

---

## 1. How I approached it

I used the same loop for both problems:

```
 Explore the data  →  Name each trap with a concrete example  →  Design a fix per trap
        ↑                                                              ↓
 Error analysis   ←  Measure on held-out data (never on training rows)  ←  Build
```

Three principles guided the work:

1. **Evidence before code.** Every design decision below points to a concrete row in the data or a primary source. I never assumed "the data is probably like X".
2. **Measure honestly.** Problem A uses cross-validation on held-out IDs, and the threshold is chosen out-of-fold. In Problem B, confidence means *the probability that my verdict is right*, not how sure I feel.
3. **Know when to stop.** Some true matches and some claims *cannot* be recovered from the evidence available. A senior answer says so and does not guess.

---

## 2. Problem A: Record Linkage

### 2.1 The problem in one paragraph

Two registers (`register_a.csv`, `register_b.csv`) each hold 50,000 company records with `name, jurisdiction, city, address_line, incorporated, registry_ref`. The task is to output every pair `(A_id, B_id)` that refers to the **same real-world company**. `sample_key.csv` labels 2,569 rows covering about 2,500 A records. About 37% of those have **no** match in B. Comparing every A with every B means **2.5 billion** pairs, so brute force is ruled out.

### 2.2 Main issues found in the data, and how I found them

I profiled each column (null rates, format distributions, value counts). Then I read 40 random labelled pairs and every pair whose names had low token overlap. Each issue below came from that profiling.

| # | Issue | Example from the data | How I found it | Why it matters |
|---|---|---|---|---|
| 1 | **Renamed companies**: the same entity under a totally different name | `lintel & co holdings n.v.` ↔ `Noryer Overseas Trading N.V.` | Listed labelled matches whose name-token Jaccard is below 0.2 | Any name-based matcher misses these. This is the deliberate trap |
| 2 | **Decoys**: different companies with near-identical names | `Shantura…` vs `Shantuna…`, `Bharwan` vs `Bharan` | Looked at the nearest-name neighbours of key rows labelled *no match* | Fuzzy name matching alone gives many false positives |
| 3 | **Ambiguous dates** (dd/mm and mm/dd mixed) | `01/09/1974` ↔ `9 Jan 1974`, but `01/09/1981` ↔ `1 Sep 1981` | Regex-profiled the date shapes: 5 formats, plus `-` and `N/A` | Picking one format turns true matches into false "date conflicts" |
| 4 | **Not one-to-one** | 66 key A ids map to 2+ B, and some B map to 2+ A | Counted duplicates per id in the key | A 1:1 assignment (e.g. Hungarian) would *lose* correct pairs |
| 5 | **Registry ref has different prefixes** but the same digits | `A38688445` ↔ `B38688445` | Compared ref digits on labelled pairs: 142/142 equal, 0 collisions | A perfect signal, but only **28%** of rows have it |
| 6 | **Legal-form chaos** | `Pte. Ltd.` / `PTE LTD` / `Pet. Ltd.` / `G.M.B.H.` / `Aktinegesellschaft` / `Liimted` / `Kabushik Kaisha` | Counted the last two tokens of every name | Must be normalised, or legal form becomes noise instead of a signal |
| 7 | **Abbreviations & typos** | `Elec.`, `Chem.`, `Engg`, `O/S`, `Infra`, `Bors.`, `Grantie`, `Txetiles` | Read the false negatives from the first version of the model | Exact or token matching misses them |
| 8 | **Merged, split and truncated words** | `Globa lFasteners`, `Halyx Internatio`, `Maplecroft Impo` | Found names with no legal suffix | Token-based keys break, so I also compare the name with spaces removed |
| 9 | **City codes & misplaced fields** | `MUN`, `DUS`, `SIN`; full addresses typed into the `city` column | Value counts on `city` | City equality would wrongly read as a conflict |
| 10 | **Missing data everywhere** | Ref missing in 72% of rows, address in 55%, date in 38%, city in 22%, some names blank | Null-rate profiling | "Unknown" must stay **separate** from "different" |

### 2.3 Architecture

```mermaid
flowchart LR
    A[register_a.csv] --> N[Normalise<br/>normalize.py]
    B[register_b.csv] --> N
    N --> BL[Blocking<br/>typo-tolerant keys<br/>+ ref / address / date keys]
    BL -->|millions of pairs| PF[Prefilter<br/>hard evidence OR<br/>trigram Dice ≥ 0.55]
    PF -->|580k pairs| FE[Pair features<br/>28 signals]
    FE --> LR[Logistic regression<br/>trained on sample_key]
    K[sample_key.csv] --> LR
    LR --> T[Threshold chosen by<br/>out-of-fold F1]
    T --> O[matches.csv<br/>many-to-many]
```

| Stage | Output size | Recall kept (on key) | Purpose |
|---|---|---|---|
| All pairs | 2.5 × 10⁹ | 100% | Not feasible |
| Blocking + prefilter | ~580,000 | **96.2%** (1587/1649) | Cut the work by about 4,000× |
| Classifier @ 0.91 | 30,898 output pairs | 93.6% | Precision 0.988 |

### 2.4 Fix for each issue

**#1 Renamed companies: match on evidence, not names.**
Blocking adds three *non-name* keys: exact registry-ref digits, exact normalised address, and exact full incorporation date. A renamed company can therefore still become a candidate. The model then decides whether the hard evidence is strong enough. A shared ref is enough. A shared date plus city usually is not, and the learned weights show this.
I **deliberately did not** match renames that share only city and legal form. In the key, most of the 62 true pairs that blocking never reaches are renames with *no* corroborating field at all, for example `RAVITH CHEMICALS LLC, Chicago` ↔ `Bharan Allied Pigments LLC, Chicago`. Matching on city alone would pull in thousands of false positives to gain a few dozen true ones. That trade-off is a choice, not an oversight.

**#2 Decoys: conflicts weigh as much as similarities.**
Every field yields *three* states: **agree / conflict / unknown**. The model learned large negative weights for conflicts:
`legal_conflict −4.8`, `jur_conflict −4.2`, `city_conflict −3.5`, `date_conflict −3.3`, `addr_conflict −2.6`.
So `Shantura National Chem. Pte` vs `Shantara National Chemicals Pte` is accepted only if nothing contradicts it. If the date or city disagrees, it is rejected.

**#3 Ambiguous dates: keep both readings and never guess.**
`parse_date("01/09/1974")` returns {1974-01-09, 1974-09-01}. Two dates *match* if any reading overlaps, and *conflict* only if none can. A year-only date (`1974`) is its own weaker state (`date_year`), so it counts neither as a match nor as a conflict on the day.

**#4 Many-to-many: no forced assignment.**
Every pair above the threshold is output, so within-register duplicates (`Noruna Cement Corp.` and `Noruna Cement Corp`, both in B) both link to the same A, exactly as the key does.

**#5 Registry ref: treated as near-gold, but not the whole solution.**
I strip the `A`/`B` prefix and compare the digits. The model gives `ref_eq +2.6` and `ref_conflict −1.9`. With only 28% coverage, the other 72% of matches depend on everything else.

**#6–8 Name normalisation** (`normalize.py`):
- Re-join dotted acronyms: `g m b h` → `gmbh`, `p l c` → `plc`.
- Map 40+ legal-form spellings to 17 canonical codes, matching only at the **end** of the name.
- Repair typos in long legal words: one edit or a transposition (`Liimted`, `Aktinegesellschaft`).
- Expand abbreviations: `Elec.→electronics`, `Engg→engineering`, `O/S→overseas`, `Infra→infrastructure`, and so on.
- Compute similarity on the **space-removed core name** (`globalfasteners`), which makes the match robust to merged and split words.
- Use transposition-aware edit distance (OSA), so `Grantie` vs `Granite` costs 1.
- Typo-tolerant blocking: each key uses `stem + industry word` with one half fuzzed (prefix or suffix only). A typo in either word still leaves at least one key in common.

**#9 Cities.** The abbreviation table is **learned from the data**: every 3-letter uppercase code whose 3-letter prefix maps to exactly one full city. Nothing is hardcoded. An address in the city column is moved to the address field.

**#10 Missing data.** "Unknown" contributes nothing, "conflict" is penalised, and "agree" is rewarded. A missing field never counts as a mismatch.

### 2.5 Evaluation methodology

- **Ground truth:** `sample_key.csv` covers about 2,500 A ids, with all their true B partners, or none.
- **Scope:** precision and recall are computed **only over A ids in the key**, because outside the key the truth is unknown.
- **5-fold CV split by A id**, not by pair, so no record appears in both train and test.
- **Threshold:** picked to maximise *out-of-fold* F1 (it lands at 0.91), then the model is refit on the full key.
- **Class imbalance** (about 1 positive per 18 candidates) is handled with positive-class weighting in the loss.
- Every held-out error is written to `cv_errors.tsv` for inspection. That file drove the second iteration.

### 2.6 Results

| Version | Change | Precision | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|---|
| v1 | Full pipeline | 0.987 | 0.928 | 0.957 | 1530 / 20 / 119 |
| **v2** | + abbreviations found in the v1 error analysis (`Infra`, `Ent.`, `Bors.`, `Kabushik Kaisha`) | **0.988** | **0.936** | **0.961** | 1543 / 19 / 106 |

**Upper bound:** blocking recall is 96.2%, so recall cannot exceed that without new blocking keys. The model recovers 1543 of the 1587 reachable pairs (**97.2%**).

The output contains 30,898 pairs covering 29,486 A records (59%). That matches the 63% match rate in the key, which is a useful sanity check that the threshold generalises.

### 2.7 Error analysis

These are the held-out errors after v2, grouped by name similarity:

| Category | FN | FP | Interpretation |
|---|---|---|---|
| Renames (name similarity < 0.6) | **73** | 3 | Mostly unrecoverable without guessing (see #1) |
| Near-name (0.6–0.9) | 19 | 5 | Heavy typos or abbreviations, vs real decoys |
| Near-identical (≥ 0.9) | 9 | 9 | Mostly within-register duplicates the key doesn't list, or decoys that differ by one letter |
| Blank name on one side | 5 | 2 | Only the other fields to go on |

**About 70% of the remaining misses are renames with no shared evidence.** That is the honest ceiling of this data, not a modelling gap.

### 2.8 Approaches considered and rejected

| Approach | Why not |
|---|---|
| **Fuzzy name match + fixed threshold** (the typical first AI answer) | High recall on typos, but falls for both traps: it misses every rename and accepts the decoys |
| **Registry ref only** | 100% precise, but only 28% coverage |
| **1:1 assignment** (Hungarian / greedy best match) | The key is many-to-many, so it would drop correct duplicate links |
| **Hand-tuned weighted score** | Works, but the weights are guesses. Logistic regression learns them from the key and *shows* them, so it stays just as interpretable |
| **Gradient boosting / embeddings / LLM matching** | Possibly +1–2 F1 points, but adds dependencies, hides the reasoning, and 2,500 labels is a small training set. Logistic regression gives readable weights I can defend line by line |
| **Splink / dedupe libraries** | Good tools (Fellegi–Sunter), but I wanted reviewers to run it with plain `python3` and to show I understand what the libraries do internally |

### 2.9 Known limitations & next steps

1. **Margin rule for decoys.** For each A, if the best and second-best B have close scores *and different names*, demote the weaker one. Expected effect: fewer near-name false positives.
2. **Transitive clustering.** Deduplicate A and B internally first, then match clusters. This should recover duplicates the key labels but that score just below the threshold.
3. **Rename rule with two strong signals:** exact address **and** exact full date both agreeing. This is very unlikely to happen by chance and would recover some renames safely.
4. **Speed.** Pure-Python Levenshtein dominates the runtime (about 6 of the 7 minutes). `rapidfuzz` or multiprocessing would make it about 20× faster, at the cost of one dependency.
5. **Metric-dependent threshold.** If scoring weights precision more heavily (F0.5) or charges a cost per false positive, raise `--threshold`. The CV log shows the full P/R curve.

---

## 3. Problem B: Claim Verification

### 3.1 The main issue

The 30 claims are written so that an answer from memory fails. They are **plausible, specific and close to true**. Most errors fall into five trap families:

| Trap | What it looks like | Claims |
|---|---|---|
| **Stale facts** | True in a model's training data, false by Dec 2026 | c-02 WTO "164" (now 166) · c-10 US left Paris "once" (2nd exit took effect 27 Jan 2026) · c-17 ATT "130" (118) · c-26 TPNW "96" (75) |
| **Right number, wrong quantity** | A real figure attached to a different measure | c-05 Rome Statute "137 parties" (137 = *signatories*; parties = 125) · c-07 Tonga "100th state party" (100th *country* to sign or join; 75th *party*) · c-28 BBNJ "117 signatories" (145) |
| **One wrong detail** | Everything true except one element | c-09 Art. 126 gives a *rule*, not the date · c-14 Sweden joined in 2024, not 2023 · c-16 Tonga *acceded*, did not sign and ratify · c-19 BBNJ: **120** days, not 60 · c-21 Comoros was 165th, not 166th |
| **Post-cutoff 2026 events** | Need live sources | c-01 BBNJ in force 17 Jan 2026 · Hungary *reversed* its ICC withdrawal (27 May 2026) · Tonga TPNW 7 Jul 2026 · first TPNW Review Conference 30 Nov–4 Dec 2026 |
| **Unverifiable by design** | Secret, anonymous or "confidential annex" sources | c-04, c-12, c-18, c-23, c-27, c-29 |

The remaining 11 claims are simply true. The last trap is **over-suspicion**: marking true claims as contradicted because everything looks like a trick.

### 3.2 Method

1. **Decompose** each claim into atomic facts (who / what / when / how many / which article).
2. **Go to the source the claim names:** the UN Treaty Collection depositary record, NATO or WTO membership pages, the treaty text itself. Secondary reporting (ICAN, ASIL, IISD, UN News) is used to *date* changes, not as the final authority.
3. **Check against the `as_of` date** (2026-12-04), not against today or a model's training cutoff. Withdrawals take effect one year after notification, so Sahel ICC withdrawals notified in 2026 do **not** reduce the 2026 party count.
4. **Assign a verdict with three rules:**
   - *supported*: every atomic fact matches the primary source.
   - *contradicted*: at least one atomic fact is provably wrong.
   - *unverifiable*: no public primary source *could* settle it. This is a positive judgement, not "I couldn't find it".
5. **Calibrate confidence** as P(verdict is correct), from 0.34 (a three-way coin flip) to 1.0.
   - About 0.95–0.97: settled historical facts (e.g. NATO founding date).
   - About 0.85–0.93: counts that change over time, with recent confirmation.
   - About 0.72–0.75: interpretive calls (c-09 "does Art. 126 *specify* the date?", c-16 "accession vs signature").
   The 0.34 floor strongly suggests a **proper scoring rule** (Brier or log-loss), so overconfidence on a hard call costs more than it gains.

### 3.3 Hardest calls (where I'd expect discussion)

- **c-09.** The date (1 July 2002) is right, but Article 126 gives a *formula*, not a date. The claim says the article "specifies" the date, so I marked it contradicted at 0.75 confidence.
- **c-13 / c-24.** The US (2002) and Russia (2016) both notified that they do not intend to become parties. That does not undo the signature, so "signed and never ratified" is still literally true. Marked supported, with the caveat stated.
- **c-16.** Some press wrote that Tonga "signed" the TPNW. The depositary act was an *accession*. Marked contradicted at 0.72.
- **c-18.** UN liquidity documents report cuts by programme, not by Treaty Section staffing. I marked it unverifiable rather than guessing.

All 30 verdicts, with source and reasoning, are in [`problem_b/build_answers.py`](problem_b/build_answers.py). I kept them as a reviewable table in code rather than hand-edited JSON.

---

## 4. Engineering decisions

| Decision | Rationale |
|---|---|
| **Python standard library only** | Reviewers can run it anywhere with `python3`. No version drift, and nothing hidden in a library |
| **Separate modules:** `normalize` → `features` → `match` | Each layer can be tested and swapped on its own: normalisation rules don't touch the model, and the model doesn't touch I/O |
| **Interpretable model** | Every weight has a sign and size I can explain in an interview (see 2.4) |
| **Error file as a first-class output** | `cv_errors.tsv` closes the build → measure → inspect loop. v2 came directly from it |
| **No magic constants from intuition** | The threshold comes from CV, the city codes from the data, and the weights from labels |
| **Verdicts as code** | `build_answers.py` produces valid JSON every time, the answers diff cleanly, and each answer sits next to its reasoning |
| **Data not committed** | The input files belong to Solvendo. The README explains where to put them |

---

## 5. How to run

```bash
# Problem A: place register_a.csv, register_b.csv, sample_key.csv in problem_a/data/
cd problem_a
python3 match.py data matches.csv --cv 5      # trains, cross-validates, writes matches.csv
python3 data/check_format.py matches.csv       # Solvendo's format checker

# Problem B
cd problem_b
python3 build_answers.py                       # writes answers.json
python3 check_format.py answers.json claims.json
```

Expected Problem A log:

```
candidates after prefilter: 580,xxx
labelled candidates 29,007; blocking recall 1587/1649
CV (5-fold) threshold=0.91  P=0.988 R=0.936 F1=0.961 tp=1543 fp=19 fn=106
wrote 30,898 pairs for 29,486 A records
```

---

## 6. Repository layout

```
.
├── README.md                 ← you are here
├── REVIEW.md                 ← working notes: problem review and checklist
├── problem_a/
│   ├── normalize.py          ← names, legal forms, dates, cities, addresses
│   ├── features.py           ← loading, blocking keys, string similarity, pair features
│   ├── match.py              ← prefilter, logistic regression, CV, threshold, output
│   ├── matches.csv           ← submission (no header)
│   └── cv_errors.tsv         ← every held-out FP/FN, for error analysis
└── problem_b/
    ├── build_answers.py      ← 30 verdicts, confidences, sources, reasoning
    └── answers.json          ← submission
```

---

*AI tools were used throughout, as Solvendo encouraged. The prompt history is submitted separately, unedited.*
