from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

HUMAN_USER_AGENTS = [
    "Mozilla/5.0 Chrome/124 Safari/537.36",
    "Mozilla/5.0 Firefox/126",
    "Mozilla/5.0 Safari/605.1.15",
    "Mozilla/5.0 Edge/124",
]
BOT_USER_AGENTS = [
    "python-requests/2.31",
    "curl/8.4.0",
    "HeadlessChrome/124",
    "Scrapy/2.11",
]
PATHS = ["/", "/pricing", "/docs", "/login", "/api/search", "/checkout", "/robots.txt"]
COUNTRIES = ["FR", "DE", "GB", "US", "TN", "NL", "PL"]


def make_event(i: int, bot: bool, rng: random.Random) -> dict:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    created_at = base + timedelta(seconds=i * rng.randint(5, 120))
    if bot:
        status = rng.choices([200, 403, 429, 503], weights=[0.25, 0.35, 0.35, 0.05])[0]
        latency_ms = max(5, rng.gauss(65, 30))
        request_count_1m = int(max(20, rng.gauss(90, 35)))
        has_cookie = rng.random() < 0.15
        user_agent = rng.choice(BOT_USER_AGENTS)
        path = rng.choices(PATHS, weights=[0.03, 0.05, 0.08, 0.35, 0.35, 0.04, 0.10])[0]
    else:
        status = rng.choices([200, 301, 404], weights=[0.88, 0.08, 0.04])[0]
        latency_ms = max(10, rng.gauss(180, 60))
        request_count_1m = int(max(1, rng.gauss(5, 3)))
        has_cookie = rng.random() < 0.90
        user_agent = rng.choice(HUMAN_USER_AGENTS)
        path = rng.choices(PATHS, weights=[0.30, 0.15, 0.20, 0.08, 0.17, 0.08, 0.02])[0]

    return {
        "_id": {"$oid": f"synthetic_{i:06d}"},
        "created_at": {"$date": created_at.isoformat()},
        "request": {
            "ip_country": rng.choice(COUNTRIES),
            "user_agent": user_agent,
            "path": path,
            "has_cookie": has_cookie,
        },
        "response": {"status": status, "latency_ms": round(latency_ms, 2)},
        "features": {"request_count_1m": request_count_1m},
        "label": int(bot),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic web-traffic dataset for local demos.")
    parser.add_argument("--output", type=Path, default=Path("examples/synthetic_web_traffic.jsonl"))
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--bot-rate", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for i in range(args.n):
            event = make_event(i, bot=rng.random() < args.bot_rate, rng=rng)
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(f"Wrote {args.n} rows to {args.output}")


if __name__ == "__main__":
    main()
