"""Price snapshots, token usage, the ledger and the cost estimator. Module M9 (docs/internals/contracts.md section 6).

Every run reports total tokens by type beside list-price dollars, because most
people pay for an agent through a plan and not per token:

- :mod:`cutscene.cost.prices`: dated price snapshots (``prices/<date>.json``)
  and :func:`price`, list-price dollars from token counts.
- :mod:`cutscene.cost.usage`: what a Claude Code or Codex run consumed, read
  from its transcript, and :func:`classify_outage`.
- :mod:`cutscene.cost.ledger`: :func:`apply_usage` fills a ``results/1``
  record; :func:`cost_rows` gives tokens, dollars and minutes per passing edit.
- :mod:`cutscene.cost.estimate`: the ``estimate_cost`` tool and
  :func:`estimate`, a range from reference jobs before history exists and a
  fitted estimate after.
"""

from cutscene.cost.estimate import REFERENCE_JOBS, calibration, estimate, features_for
from cutscene.cost.ledger import CostRow, apply_usage, cost_rows
from cutscene.cost.prices import list_snapshots, load_snapshot, price
from cutscene.cost.usage import classify_outage, parse_claude_code, parse_codex, parse_transcript

__all__ = [
    "REFERENCE_JOBS",
    "CostRow",
    "apply_usage",
    "calibration",
    "classify_outage",
    "cost_rows",
    "estimate",
    "features_for",
    "list_snapshots",
    "load_snapshot",
    "parse_claude_code",
    "parse_codex",
    "parse_transcript",
    "price",
]
