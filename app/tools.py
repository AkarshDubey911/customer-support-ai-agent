"""Demo order lookup. Refund execution is intentionally replaced by an approval gate."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lookup_order(order_id: str) -> dict:
    path = ROOT / os.getenv("ORDERS_FILE", "data/orders.json")
    orders = json.loads(path.read_text(encoding="utf-8"))
    order = orders.get(str(order_id).strip())
    if not order:
        return {"found": False, "message": "I couldn't find that demo order. Check the order number."}
    return {"found": True, "order_id": str(order_id), **order}


def refund_result(approved: bool) -> str:
    return "Refund request approved for manual processing. No payment was made." if approved else "Refund request rejected by a human reviewer. No payment was made."

