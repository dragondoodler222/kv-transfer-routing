# Reads Modal's billing API directly because CLI --csv wraps lines in narrow terminals.

import argparse
import datetime as dt
from collections import defaultdict
from decimal import Decimal

import modal

from experiments.registry import positive_int

# Current apps plus the experiment app's earlier name.
APPS = {"kvrelay-experiment", "kvrelay-deepseek", "kvrelay-vllm", "kvrelay"}


def main() -> None:
    parser = argparse.ArgumentParser(description="what our Modal apps have cost")
    parser.add_argument(
        "--days", type=positive_int, help="the last N days, today included (default: this month)"
    )
    args = parser.parse_args()
    now = dt.datetime.now(dt.UTC)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = today.replace(day=1)
    if args.days is not None:
        start = today - dt.timedelta(days=args.days - 1)
    billing = modal.Workspace.from_context().billing
    # Modal reports full days only after UTC midnight; fetch today hourly.
    items = []
    if start < today:
        items += billing.report(start=start, end=today, resolution="d")
    if now > today:
        items += billing.report(start=today, end=now, resolution="h")
    days: dict[str, Decimal] = defaultdict(Decimal)
    resources: dict[str, Decimal] = defaultdict(Decimal)
    for item in items:
        if item.description not in APPS:
            continue
        days[item.interval_start.date().isoformat()] += item.cost
        for resource, cost in item.cost_by_resource.items():
            resources[resource] += cost
    total = sum(days.values(), Decimal())
    print(f"kvrelay apps since {start.date()} (UTC): ${total:,.2f}")
    for day, cost in sorted(days.items()):
        so_far = "  (so far)" if day == today.date().isoformat() else ""
        print(f"  {day}  ${cost:>9,.2f}{so_far}")
    print("by resource: " + ", ".join(f"{r} ${c:,.2f}" for r, c in sorted(resources.items())))


if __name__ == "__main__":
    main()
