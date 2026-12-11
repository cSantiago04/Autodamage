"""
calibration.py
Checks the price table (cost_tables.json) against published US repair-cost ranges for
common jobs on a standard (non-luxury) car.

For each benchmark it prices the same job with the estimator and reports:
  - estimate range vs. published range
  - midpoint ratio (estimate midpoint / published midpoint; 1.00 = centered)
  - whether the two ranges overlap

The published ranges come from consumer cost guides (cited per row). They disagree with
each other and are broad, so they're a sanity check, not ground truth; real calibration
would use actual shop quotes.

Usage (from repo root):
    python -m src.costestimation.calibration
"""

from src.costestimation.estimator import load_tables, price_line

# (name, cost-table part, internal action, size, published [low, high] USD, source)
BENCHMARKS = [
    ("Bumper cover repair + refinish", "bumper", "repair", "moderate", [200, 900],
     "https://tpautorepair.net/is-it-worth-replacing-a-front-bumper/"),
    ("Bumper cover replace, painted", "bumper", "replace", "severe", [800, 2500],
     "https://www.thepricer.org/cost-to-replace-a-rear-bumper/"),
    ("Small door dent, paintless", "door", "pdr", "minor", [75, 250],
     "https://www.thepricer.org/paintless-dent-repair-cost/"),
    ("Door dent, bodywork + paint", "door", "repair", "moderate", [400, 1200],
     "https://www.chase.com/personal/auto/education/maintenance/how-much-to-fix-a-dent-in-a-car"),
    ("Scratch into color coat, one panel", "door", "refinish_only", "moderate", [400, 1000],
     "https://engineerfix.com/how-much-does-it-cost-to-fix-a-paint-scratch-on-a-car/"),
    ("Headlight assembly replace", "headlight", "replace", "severe", [250, 1200],
     "https://www.synchrony.com/blog/automotive/headlight-replacement-cost"),
    ("Tail light assembly replace", "taillight", "replace", "severe", [150, 500],
     "https://blog.beforward.jp/auto-parts/tail-light-replacement-cost-what-to-expect-and-how-to-save.html"),
    ("Windshield replace (incl. newer cars w/ ADAS)", "windshield", "replace", "severe", [300, 1500],
     "https://www.checkbook.org/national/auto-glass-repair/"),
    ("Side window replace", "side_window", "replace", "severe", [150, 500],
     "https://www.checkbook.org/national/auto-glass-repair/"),
    ("Rear window replace", "rear_window", "replace", "severe", [120, 700],
     "https://baldwin.com/insights/navigating-car-window-replacement-costs/"),
    ("Fender replace", "fender", "replace", "severe", [300, 900],
     "https://www.jegs.com/tech-articles/body-panel-replacement-guide-cost-installation-prep/"),
    ("Hood replace", "hood", "replace", "severe", [400, 1000],
     "https://www.jegs.com/tech-articles/body-panel-replacement-guide-cost-installation-prep/"),
    ("Quarter panel replace", "quarter_panel", "replace", "severe", [1200, 3000],
     "https://www.jdpower.com/cars/shopping-guides/how-much-does-it-cost-to-fix-the-quarter-panel-on-my-car"),
    ("Side mirror assembly replace", "side_mirror", "replace", "severe", [150, 600],
     "https://www.jdpower.com/cars/shopping-guides/how-much-does-it-cost-to-replace-a-car-side-mirror"),
    ("Flat tire plug / patch", "tire", "flat_repair", "minor", [20, 75],
     "https://jerry.ai/car-repair/estimates/tire-plug-or-patch-repair-cost/"),
    ("Tire replace, mounted + balanced", "tire", "replace", "severe", [140, 260],
     "https://www.synchrony.com/blog/automotive/cost-of-new-car-tires"),
    ("Wheel curb rash repair", "wheel", "flat_repair", "minor", [100, 250],
     "https://www.thepricer.org/curb-rash-repair-cost/"),
]


def run(tables=None):
    tables = tables or load_tables()
    rate = tables["labor_rate_per_hour"]
    rows = []
    for name, key, action, size, published, source in BENCHMARKS:
        est = price_line(tables["parts"][key], action, size, rate, 1.0, 1.0, tables)["total"]
        mid_ratio = (est[0] + est[1]) / (published[0] + published[1])
        overlap = est[0] <= published[1] and published[0] <= est[1]
        rows.append({"name": name, "estimate": est, "published": published,
                     "mid_ratio": mid_ratio, "overlap": overlap, "source": source})
    return rows


def main():
    rows = run()
    print(f"{'job':<46} {'estimate':>15} {'published':>15} {'mid ratio':>10}  overlap")
    for r in rows:
        e, p = r["estimate"], r["published"]
        flag = "" if 0.75 <= r["mid_ratio"] <= 1.33 else "  <-- off"
        print(f"{r['name']:<46} ${e[0]:>5,}-{e[1]:>6,} ${p[0]:>5,}-{p[1]:>6,} {r['mid_ratio']:>10.2f}  "
              f"{'yes' if r['overlap'] else 'NO'}{flag}")
    within = sum(0.75 <= r["mid_ratio"] <= 1.33 for r in rows)
    print(f"\n{within}/{len(rows)} jobs with estimate midpoint within -25%/+33% of the published midpoint; "
          f"{sum(r['overlap'] for r in rows)}/{len(rows)} ranges overlap")


if __name__ == "__main__":
    main()
