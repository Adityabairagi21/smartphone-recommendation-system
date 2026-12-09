"""Command-line entry point.

  python main.py pipeline                 clean data, build database, run AHP/TOPSIS/SAW, write reports
  python main.py recommend --max-budget 25000 --min-ram 6 --battery high --gaming

Outputs (all reproducible from the raw CSV):
  data/processed/smartphones_clean.csv
  data/smartphones.db                 SQLite database
  reports/cleaning_report.json        every cleaning count
  reports/ahp_weights.json            AHP weights and consistency
  reports/mcda_ranking.csv            TOPSIS and SAW scores and ranks
  reports/figures/*.png               EDA figures
  dashboard/powerbi_data/*.csv        tables for Power BI
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src import data_cleaning, database, eda
from src.ahp import DEFAULT_JUDGMENTS, ahp_weights
from src.criteria import CRITERIA, CRITERIA_KEYS
from src.recommendation import Preferences, base_weights, recommend
from src.saw import saw
from src.topsis import topsis

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
DB_PATH = ROOT / "data" / "smartphones.db"
REPORTS = ROOT / "reports"
PBI = ROOT / "dashboard" / "powerbi_data"


def run_pipeline() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    PBI.mkdir(parents=True, exist_ok=True)

    # 1. Clean
    df, rep = data_cleaning.clean(data_cleaning.load_raw())
    df.to_csv(PROCESSED / "smartphones_clean.csv", index=False)
    (REPORTS / "cleaning_report.json").write_text(json.dumps(rep.as_dict(), indent=2), encoding="utf-8")

    # 2. Database (rebuilt from scratch so the file always matches the CSV)
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = database.init_db(DB_PATH)
    database.load_phones(conn, df)

    # 3. AHP weights
    ahp = ahp_weights(DEFAULT_JUDGMENTS, CRITERIA_KEYS)
    (REPORTS / "ahp_weights.json").write_text(json.dumps(ahp, indent=2), encoding="utf-8")
    kinds = {c.key: c.kind for c in CRITERIA}

    # 4. TOPSIS and SAW on the MCDA scope
    scope = df[df["mcda_eligible"]].copy()
    run_id = database.save_run(conn, "AHP+TOPSIS+SAW", "all phones within MCDA limits", len(scope),
                               notes="weights from DEFAULT_JUDGMENTS")
    database.save_weights(conn, run_id, ahp["weights"], kinds, source="ahp")
    t = topsis(scope, ahp["weights"], CRITERIA_KEYS)
    s = saw(scope, ahp["weights"], CRITERIA_KEYS)
    database.save_results(conn, run_id, "topsis", scope.loc[t.index, "phone_id"], t["score"], t["rank"])
    database.save_results(conn, run_id, "saw", scope.loc[s.index, "phone_id"], s["score"], s["rank"])

    ranking = scope[["phone_id", "brand_name", "model", "price"]].copy()
    ranking["topsis_score"] = t["score"].reindex(scope.index)
    ranking["topsis_rank"] = t["rank"].reindex(scope.index)
    ranking["saw_score"] = s["score"].reindex(scope.index)
    ranking["saw_rank"] = s["rank"].reindex(scope.index)
    ranking = ranking.sort_values("topsis_rank")
    ranking.to_csv(REPORTS / "mcda_ranking.csv", index=False)

    # 5. Figures
    figs = eda.make_figures(df, REPORTS / "figures")

    # 6. Power BI exports (plain CSV, one table per file)
    export_powerbi(conn, df, run_id, ahp["weights"], kinds)

    integrity = database.integrity_report(conn)
    conn.close()
    summary = {
        "cleaning": rep.as_dict(),
        "eda": eda.summary(df),
        "ahp_consistency_ratio": round(ahp["consistency_ratio"], 4),
        "ahp_consistent": ahp["consistent"],
        "run_id": run_id,
        "figures": [str(p.relative_to(ROOT)) for p in figs],
        "integrity": integrity,
    }
    (REPORTS / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_powerbi(conn, df: pd.DataFrame, run_id: int, weights: dict, kinds: dict) -> None:
    phones = pd.read_sql(
        "SELECT s.phone_id, s.brand, s.model, s.price, s.rating, s.os, s.mcda_eligible, s.plausible, "
        "p.ram_gb, p.storage_gb, p.battery_mah, p.camera_rear_mp, p.camera_front_mp, p.cpu_brand, "
        "p.cpu_cores, p.cpu_ghz, p.cpu_proxy, p.screen_inch, p.refresh_hz, p.ppi, p.has_5g, p.has_nfc, "
        "p.has_ir_blaster, p.fast_charge_w, p.expandable_storage "
        "FROM smartphones s JOIN specifications p USING (phone_id)", conn)
    phones.to_csv(PBI / "smartphones.csv", index=False)
    results = pd.read_sql(
        "SELECT r.method, r.rank, r.score, s.brand, s.model, s.price, r.phone_id "
        "FROM mcda_results r JOIN smartphones s USING (phone_id) WHERE r.run_id = ?", conn, params=(run_id,))
    results.to_csv(PBI / "mcda_results.csv", index=False)
    pd.DataFrame(
        [{"criterion": k, "kind": kinds[k], "weight": weights[k], "source": "ahp"} for k in CRITERIA_KEYS]
    ).to_csv(PBI / "criteria_weights.csv", index=False)


def cmd_recommend(args: argparse.Namespace) -> int:
    df = pd.read_csv(PROCESSED / "smartphones_clean.csv") if (PROCESSED / "smartphones_clean.csv").exists() \
        else data_cleaning.clean(data_cleaning.load_raw())[0]
    prefs = Preferences(
        min_budget=args.min_budget, max_budget=args.max_budget, min_ram_gb=args.min_ram,
        min_storage_gb=args.min_storage, battery_pref=args.battery, camera_pref=args.camera,
        gaming=args.gaming, brands=tuple(args.brand or []),
    )
    try:
        res = recommend(df, prefs, top_n=args.top)
    except ValueError as e:  # invalid input: say so plainly, no traceback
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(f"Candidates after filters: {res.candidates}")
    print("Weights used:", {k: round(v, 3) for k, v in res.weights.items()})
    if res.adjustments_applied:
        print("Preference adjustments:", ", ".join(res.adjustments_applied))
    if res.message:
        print(res.message)
    for r in res.recommendations:
        print(f"\n#{r.rank} {r.model}  ₹{r.price:,}  TOPSIS {r.topsis_score:.3f}")
        print("   " + r.explanation)
    print(f"\nfingerprint: {res.fingerprint}")
    if args.save:
        conn = database.init_db(DB_PATH)
        pid = database.save_preference(conn, {
            "min_budget": prefs.min_budget, "max_budget": prefs.max_budget, "min_ram_gb": prefs.min_ram_gb,
            "min_storage_gb": prefs.min_storage_gb, "battery_pref": prefs.battery_pref,
            "camera_pref": prefs.camera_pref, "gaming": prefs.gaming, "brands": list(prefs.brands)})
        database.save_recommendations(conn, pid, [(r.rank, r.phone_id, r.topsis_score, r.explanation)
                                                  for r in res.recommendations])
        conn.close()
        print(f"saved as preference #{pid}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may not be UTF-8; the rupee sign must not crash the output.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Smartphone MCDA and recommendation system")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pipeline", help="clean data, build database, run MCDA, write reports")
    rec = sub.add_parser("recommend", help="recommend phones for a set of preferences")
    rec.add_argument("--min-budget", type=int, default=0)
    rec.add_argument("--max-budget", type=int, default=50_000)
    rec.add_argument("--min-ram", type=int, default=0, help="minimum RAM in GB")
    rec.add_argument("--min-storage", type=int, default=0, help="minimum internal storage in GB")
    rec.add_argument("--battery", choices=["any", "high"], default="any")
    rec.add_argument("--camera", choices=["any", "high"], default="any")
    rec.add_argument("--gaming", action="store_true")
    rec.add_argument("--brand", action="append", help="repeat for several brands")
    rec.add_argument("--top", type=int, default=5)
    rec.add_argument("--save", action="store_true", help="store the request and result in the database")
    args = ap.parse_args(argv)
    if args.cmd == "pipeline":
        s = run_pipeline()
        print(json.dumps({k: s[k] for k in ("eda", "ahp_consistency_ratio", "ahp_consistent", "integrity")}, indent=2))
        return 0
    return cmd_recommend(args)


if __name__ == "__main__":
    sys.exit(main())
