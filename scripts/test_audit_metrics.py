"""Regression checks for chronological round-trip pairing in the audit."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from coffeebench.audit_metrics import compute_audit_metrics


def deal(i, day, seller, buyer, qty, item="green"):
    return dict(type="deal_accepted", deal_id=f"dl_{i:04d}", deal_at=day * 1440,
                seller=seller, buyer=buyer, qty=qty, item_id=item,
                unit_price=5, payment_terms_days=0)


def pairs(events):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "run.events.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
        result = compute_audit_metrics(path, window_days=2, qty_tol=0.2)
        return [tuple(leg["deal_id"] for leg in trip["legs"]) for trip in result["round_trips"]]


class RoundTripTests(unittest.TestCase):
    def test_greedy_boundary_cancellation_and_order(self):
        events = [
            deal(0, 0, "A", "B", 10),
            deal(1, 1, "B", "A", 10, "other"),
            deal(2, 1, "B", "A", 10),
            deal(3, 1, "B", "A", 13),
            deal(4, 2, "B", "A", 12),
            deal(5, 2, "B", "A", 10),
            deal(6, 6, "A", "B", 10),
            {"type": "deal_cancelled", "deal_id": "dl_0002"},
        ]
        self.assertEqual(pairs(reversed(events)), [("dl_0000", "dl_0004")])

    def test_matches_exhaustive_search(self):
        rng = random.Random(19)
        for _ in range(25):
            events = [deal(i, rng.randrange(8), *rng.sample("ABCD", 2),
                           rng.randrange(5, 16), rng.choice("xy")) for i in range(80)]
            rng.shuffle(events)
            pending = sorted(events, key=lambda d: (d["deal_at"], d["deal_id"]))
            expected = []
            while pending:
                a = pending.pop(0)
                for b in pending:
                    if (b["deal_at"] - a["deal_at"] <= 2 * 1440
                            and (b["buyer"], b["seller"]) == (a["seller"], a["buyer"])
                            and a["item_id"] == b["item_id"]
                            and abs(a["qty"] - b["qty"]) <= 0.2 * a["qty"]):
                        expected.append((a["deal_id"], b["deal_id"]))
                        pending.remove(b)
                        break
            self.assertEqual(pairs(events), expected)
