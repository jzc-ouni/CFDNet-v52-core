#!/usr/bin/env python3
"""Protocol-B-safe wrapper for qwen397B factor-pair arbitration.

It reuses the battle-tested v5.1 arbitration runner, but removes
candidate_label from the prompt payload entirely. This keeps v5.2 Protocol B
clean: the arbiter sees factor text, 35B relation label, and label-agnostic
arbitration reasons only.
"""

from __future__ import annotations

from typing import Any

import annotate_factor_pair_arbitration_397b as base


def prompt_pair(row: dict[str, Any]) -> dict[str, Any]:
    inp = row.get("input", {})
    return {
        "pair_id": row.get("pair_id") or inp.get("pair_id"),
        "risk_groups": inp.get("risk_groups") or [],
        "arbitration_reasons": row.get("arbitration_reasons") or [],
        "qwen35b_annotation": row.get("qwen35b_annotation"),
        "query_factor": base.compact_factor(inp.get("query_factor", {})),
        "candidate_factor": base.compact_factor(inp.get("candidate_factor", {})),
    }


base.prompt_pair = prompt_pair


if __name__ == "__main__":
    raise SystemExit(base.main())
