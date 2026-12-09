# Smartphone Recommendation System (MCDA)

Ranks smartphones with **TOPSIS** and **SAW**, derives criterion weights with **AHP**, and
recommends phones for a set of budget and need preferences. Results are stored in SQLite and
exported for Power BI.

## Run

```
pip install -r requirements.txt
python main.py pipeline                       # clean, build database, run MCDA, write reports
python main.py recommend --min-budget 10000 --max-budget 25000 --min-ram 6 --battery high --save
python -m pytest                              # 39 tests
```

Options for `recommend`: `--min-budget --max-budget --min-ram --min-storage --battery any|high
--camera any|high --gaming --brand NAME (repeatable) --top N --save`.

## Method

1. **Cleaning** (`src/data_cleaning.py`): duplicate removal, plausibility flags, missing values kept
   (not imputed), engineered columns (`cpu_proxy`, `ppi`). Every count is written to
   `reports/cleaning_report.json`.
2. **Scope** (`src/criteria.py`): phones with a missing criterion are not ranked; phones above
   ₹1,50,000 or 10,000 mAh are excluded from ranking (they stay in the database). Limits are constants.
3. **AHP** (`src/ahp.py`): Saaty 1–9 pairwise matrix over six criteria (price, CPU proxy, battery,
   camera, RAM, storage) → weights, λmax, CI, CR. Limit CR < 0.10.
4. **TOPSIS** and **SAW** (`src/topsis.py`, `src/saw.py`): vector and min-max normalisation.
   Price is a cost criterion; the rest are benefit criteria.
5. **Recommendation** (`src/recommendation.py`): hard filters (budget, RAM, storage, brand) → preference
   adjusts base weights by fixed factors (battery ×1.5, camera ×1.5, gaming CPU ×2 and RAM ×1.5) →
   TOPSIS → top N with a generated explanation. Deterministic; the `fingerprint` identifies the input.

## Outputs

| File | Content |
|---|---|
| `data/processed/smartphones_clean.csv` | cleaned dataset |
| `data/smartphones.db` | SQLite (7 tables, foreign keys and CHECK constraints) |
| `reports/cleaning_report.json` | cleaning counts |
| `reports/ahp_weights.json` | AHP weights and consistency |
| `reports/mcda_ranking.csv` | TOPSIS and SAW scores and ranks |
| `reports/figures/*.png` | EDA figures |
| `dashboard/powerbi_data/*.csv` | tables for Power BI; DAX in `dashboard/powerbi_measures.dax` |

## Limitations (read before using the results)

- **Dataset source is not documented.** `data/raw/smartphones_cleaned_v6.csv` was copied from
  `Downloads`; its origin and licence must be recorded before publishing.
- **No SRS document was available** in the project. Requirements are taken from the project
  brief only.
- **CPU is a proxy** (cores × clock GHz), not a benchmark score. Rankings that depend on CPU
  performance are approximate.
- **AHP judgments are a documented starting point, not measured preferences.** They have not been
  validated with users. Change `DEFAULT_JUDGMENTS` in `src/ahp.py` to reflect actual priorities.
- **TOPSIS and SAW disagree substantially**: Spearman correlation of their ranks is about 0.39
  on the full candidate set. Both are shown; neither is declared the "true" answer.
- **Power BI `.pbix` is not included.** Build it in Power BI Desktop from `dashboard/powerbi_data/`
  using the measures in `dashboard/powerbi_measures.dax`.
- Explanations describe relative standing within the candidate set, not absolute quality.
