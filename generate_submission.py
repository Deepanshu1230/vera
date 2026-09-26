#!/usr/bin/env python3
"""
generate_submission.py — produces submission.jsonl (challenge-brief.md §7.2) by running
the same compose() function bot.py uses, directly over the dataset's 30 canonical test
pairs (dataset/test_pairs.json). No HTTP server needed for this step.

Usage:
    export LLM_PROVIDER=anthropic
    export LLM_API_KEY=sk-ant-...
    python generate_submission.py --dataset ./dataset --out submission.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from composer import compose


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="./dataset", help="Path to the expanded dataset directory")
    parser.add_argument("--out", default="submission.jsonl", help="Output JSONL path")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    test_pairs = load_json(dataset_dir / "test_pairs.json")["pairs"]

    categories = {p.stem: load_json(p) for p in (dataset_dir / "categories").glob("*.json")}
    merchants = {p.stem: load_json(p) for p in (dataset_dir / "merchants").glob("*.json")}
    customers = {p.stem: load_json(p) for p in (dataset_dir / "customers").glob("*.json")}
    triggers = {p.stem: load_json(p) for p in (dataset_dir / "triggers").glob("*.json")}

    print(f"Loaded {len(categories)} categories, {len(merchants)} merchants, "
          f"{len(customers)} customers, {len(triggers)} triggers, {len(test_pairs)} test pairs")

    lines = []
    for pair in test_pairs:
        test_id = pair["test_id"]
        trigger = triggers.get(pair["trigger_id"])
        merchant = merchants.get(pair["merchant_id"])
        if trigger is None or merchant is None:
            print(f"  [{test_id}] SKIPPED — missing trigger or merchant in dataset")
            continue

        category = categories.get(merchant.get("category_slug"))
        customer = customers.get(pair["customer_id"]) if pair.get("customer_id") else None

        if category is None:
            print(f"  [{test_id}] SKIPPED — missing category {merchant.get('category_slug')!r}")
            continue
        import time
        time.sleep(20)    
        result = compose(category, merchant, trigger, customer)
        line = {"test_id": test_id, **result}
        lines.append(line)
        status = "OK" if result.get("body") else "EMPTY"
        print(f"  [{test_id}] {status} — {result.get('body', '')[:70]!r}")

    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(lines)} lines to {out_path}")


if __name__ == "__main__":
    main()
