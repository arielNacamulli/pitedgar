"""Scarica i company facts di 5 ticker e mostra gli earnings TTM (trailing 12 mesi).

Usa la pipeline di pitedgar su un campione: i company facts per ticker (non lo zip
bulk), il parser con i suoi alias e il TTM della libreria (`PitQuery.ttm`): la somma
di quattro trimestri consecutivi, il Q4 derivato dal 10-K, point-in-time per data di
deposito, con una riga solo quando il TTM cambia.

Run:
    python examples/fetch_earnings.py --identity "Name name@email.com"
"""

import argparse
import time
from pathlib import Path

import requests

from pitedgar import PitEdgarConfig, PitQuery, build_cik_map, parse_all
from pitedgar.store import ArtefactStore

_ROOT = Path(__file__).parent.parent

TICKERS = ["TSLA", "NVDA", "MSFT", "GOOGL", "JNJ"]

# Metriche: label → concept canonico (il parser vi riconduce gli alias, es. per i ricavi
# RevenueFromContractWithCustomerExcludingAssessedTax → Revenues).
METRICS = {
    "Revenue (TTM)": "us-gaap:Revenues",
    "Gross Profit (TTM)": "us-gaap:GrossProfit",
    "Operating Income (TTM)": "us-gaap:OperatingIncomeLoss",
    "Net Income (TTM)": "us-gaap:NetIncomeLoss",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="TTM earnings for a few tickers")
    parser.add_argument("--identity", required=True, help='SEC identity, e.g. "Name name@email.com"')
    parser.add_argument("--data-dir", type=Path, default=_ROOT / "data/fetch_earnings")
    args = parser.parse_args()

    config = PitEdgarConfig(
        edgar_identity=args.identity, data_dir=args.data_dir, concepts=list(METRICS.values())
    )
    config.ensure_dirs()

    # --- Step 1: ticker → CIK (la mappa è in cache nello store dopo la prima volta) ---
    print("=== Step 1: Mapping tickers → CIK ===")
    cik_map = build_cik_map(TICKERS, config)
    for ticker, row in cik_map.loc[TICKERS].iterrows():
        print(f"  {ticker} → CIK {row['cik']}")

    # --- Step 2: company facts JSON, uno per ticker ---
    print("\n=== Step 2: Downloading company facts JSON ===")
    for ticker, row in cik_map.loc[TICKERS].iterrows():
        json_path = config.facts_dir / f"CIK{row['cik']}.json"
        if json_path.exists():
            print(f"  {ticker}: già in cache")
            continue
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{row['cik']}.json"
        print(f"  {ticker}: GET {url} ...", end="", flush=True)
        resp = requests.get(url, headers={"User-Agent": config.edgar_identity}, timeout=60)
        resp.raise_for_status()
        json_path.write_bytes(resp.content)
        print(f" {len(resp.content) / 1024:.0f} KB")
        time.sleep(0.5)

    # --- Step 3: parsing (force: i JSON per ticker non hanno lo zip bulk che li data) ---
    print("\n=== Step 3: Parsing ===")
    parse_all(config, cik_map.loc[TICKERS], force=True, n_workers=1)
    q = PitQuery(ArtefactStore.from_config(config).financials_path, tickers=TICKERS)

    # --- Step 4: TTM della libreria, ultimi 6 eventi per metrica ---
    print("\n" + "=" * 70)
    print("  EARNINGS TTM — ultimi 6 eventi (4 trimestri consecutivi, PIT per filed)")
    print("=" * 70)
    for ticker in TICKERS:
        print(f"\n{'─' * 70}\n  {ticker}\n{'─' * 70}")
        for label, concept in METRICS.items():
            ttm = q.ttm(ticker, concept)
            if ttm.empty:
                print(f"\n  [{label}]  (nessun dato)")
                continue
            print(f"\n  [{label}]  concept: {concept}")
            print(f"  {'end':<12} {'filed':<12} {'TTM':>20}")
            print(f"  {'─' * 46}")
            for _, r in ttm.sort_values("filed", ascending=False).head(6).iterrows():
                print(
                    f"  {r['ttm_end_max'].date()!s:<12} {r['filed'].date()!s:<12} {r['ttm_val'] / 1e9:>18.3f} B$"
                )


if __name__ == "__main__":
    main()
