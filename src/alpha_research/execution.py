"""Round-execution logic as pure functions plus a CLI skeleton.

Nothing here talks to a network. All platform interaction goes through the
:class:`PlatformClient` protocol, which a real deployment implements with its own SDK and
credentials (kept outside this repository). The decision logic -- *is the round open, has this
model already submitted, are the predictions valid, which files to write* -- is pure and
unit-tested.

Flow mirrored from the research watcher
---------------------------------------
1. poll ``client.cadence()`` until ``open_window == wanted_round`` and not ``intake_fenced``;
2. download the live split, run every portfolio artifact in a clean load;
3. validate each prediction frame (index equality, ``[0, 1]``, no NaN) and write it;
4. submit each model unless a duplicate guard says it already landed; re-check the cadence
   right before submitting so a round boundary cannot be crossed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class Cadence:
    phase: str
    open_window: Optional[str]
    intake_fenced: bool
    phase_ends_at: Optional[str] = None

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Cadence":
        return Cadence(phase=str(d.get("phase")), open_window=d.get("open_window"),
                       intake_fenced=bool(d.get("intake_fenced", True)), phase_ends_at=d.get("phase_ends_at"))


@dataclass(frozen=True)
class PortfolioEntry:
    """One deployable model: a label, the platform model handle, and the artifact path."""

    label: str
    model_id: str
    pkl_path: str


class PlatformClient(Protocol):
    """Minimal interface a real client must provide (implemented outside this repo)."""

    def cadence(self) -> Mapping[str, Any]: ...
    def download_live(self, output_path: str) -> str: ...
    def submission_status(self, model_id: str, window: str) -> Mapping[str, Any]: ...
    def submit(self, model_id: str, predictions_path: str, pkl_path: str, client_label: str) -> Mapping[str, Any]: ...


def round_is_open(cad: Cadence, wanted: str) -> bool:
    """True iff the wanted window is open and intake is not fenced."""
    return cad.open_window == wanted and not cad.intake_fenced


def validate_predictions(pred: pd.DataFrame, live_index: pd.Index) -> List[str]:
    """Return a list of problems (empty == valid)."""
    problems: List[str] = []
    if list(pred.columns) != ["prediction"]:
        return ["expected exactly one prediction column named prediction"]
    if not pred.index.is_unique or not live_index.is_unique:
        problems.append("duplicate row ids")
    s = pred.iloc[:, 0]
    if not pred.index.equals(live_index):
        problems.append("index does not equal the live index")
    if s.isna().any():
        problems.append(f"{int(s.isna().sum())} NaN predictions")
    if not s.between(0, 1).all():
        problems.append("predictions outside [0, 1]")
    if s.nunique() <= 1:
        problems.append("constant predictions")
    return problems


def already_submitted(status: Mapping[str, Any]) -> bool:
    """Duplicate guard: any entry flagged submitted/accepted or carrying an upload id counts."""
    entries = status.get("submissions") or status.get("entries") or []
    return any(e.get("submitted") or e.get("accepted") or e.get("upload_id") for e in entries)


def run_portfolio(load_fn: Callable[[str], Callable[..., pd.DataFrame]], portfolio: Sequence[PortfolioEntry],
                  live: pd.DataFrame, out_dir: str) -> List[Tuple[PortfolioEntry, str]]:
    """Run every artifact in a clean load, validate, write parquet. Raises on invalid output."""
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for p in portfolio:
        fn = load_fn(p.pkl_path)
        pred = fn(live)
        problems = validate_predictions(pred, live.index)
        if problems:
            raise ValueError(f"{p.label}: {'; '.join(problems)}")
        pred.index.name = "id"
        path = os.path.join(out_dir, f"sub_{p.label}.parquet")
        pred.to_parquet(path)
        items.append((p, path))
    return items


def submit_items(client: PlatformClient, items: Iterable[Tuple[PortfolioEntry, str]], window: str,
                 log: Callable[[str], None] = print) -> Dict[str, str]:
    """Submit each item with duplicate guard and a last-second cadence re-check.

    Returns ``{label: 'submitted' | 'skipped_duplicate' | 'failed:<reason>'}``.
    """
    cad = Cadence.from_dict(client.cadence())
    if not round_is_open(cad, window):
        raise RuntimeError("round changed or fenced; aborting submit")
    outcome: Dict[str, str] = {}
    for p, path in items:
        try:
            if already_submitted(client.submission_status(p.model_id, window)):
                outcome[p.label] = "skipped_duplicate"
                log(f"{p.label} already submitted for {window}; skipping")
                continue
        except Exception as ex:
            outcome[p.label] = "failed:duplicate status unavailable"
            log(f"{p.label} status check failed: {ex}")
            continue
        if not round_is_open(Cadence.from_dict(client.cadence()), window):
            outcome[p.label] = "failed:round changed or fenced"
            log(f"{p.label} not submitted: round changed or fenced")
            break
        try:
            client.submit(p.model_id, path, p.pkl_path, client_label=f"{p.label}_{window}")
            outcome[p.label] = "submitted"
            log(f"{p.label} submitted")
        except Exception as ex:
            outcome[p.label] = f"failed:{str(ex)[:200]}"
            log(f"{p.label} submit failed: {ex}")
    return outcome


def wait_for_round(client: PlatformClient, window: str, poll_seconds: float = 10.0,
                   max_polls: Optional[int] = None, sleep: Callable[[float], None] = time.sleep,
                   log: Callable[[str], None] = print) -> Cadence:
    """Poll the cadence until ``window`` is open and unfenced (or ``max_polls`` exhausted)."""
    n = 0
    while True:
        cad = Cadence.from_dict(client.cadence())
        log(f"{cad.phase} {cad.open_window} fenced={cad.intake_fenced} ends={cad.phase_ends_at}")
        if round_is_open(cad, window):
            return cad
        n += 1
        if max_polls is not None and n >= max_polls:
            raise TimeoutError(f"{window} did not open within {max_polls} polls")
        sleep(poll_seconds)


def load_portfolio(path: str) -> List[PortfolioEntry]:
    """Read ``[{label, model_id, pkl}]`` JSON (kept outside the repo; it carries identifiers)."""
    with open(path) as f:
        raw = json.load(f)
    return [PortfolioEntry(label=r["label"], model_id=r["model_id"], pkl_path=r["pkl"]) for r in raw]


def main(argv: Optional[Sequence[str]] = None, client: Optional[PlatformClient] = None) -> int:
    """CLI skeleton: ``--round round_N --portfolio portfolio.json [--submit]``.

    A real ``client`` must be injected by the caller; running without one prints the plan and
    exits, so this file can never submit anything on its own.
    """
    ap = argparse.ArgumentParser(description="round watcher skeleton (no credentials inside)")
    ap.add_argument("--round", required=True, help="window label, e.g. round_1")
    ap.add_argument("--portfolio", required=True, help="JSON list of {label, model_id, pkl}")
    ap.add_argument("--out", default="live_out")
    ap.add_argument("--submit", action="store_true", help="actually submit (requires a client)")
    ap.add_argument("--poll", type=float, default=10.0)
    args = ap.parse_args(argv)
    portfolio = load_portfolio(args.portfolio)
    if client is None:
        print(f"[dry] would watch {args.round} and run {len(portfolio)} artifacts; no client injected -> exit")
        return 0
    from .artifact import load_predict
    wait_for_round(client, args.round, poll_seconds=args.poll)
    out_dir = os.path.join(args.out, args.round)
    live_path = client.download_live(os.path.join(out_dir, "live.parquet"))
    live = pd.read_parquet(live_path)
    items = run_portfolio(load_predict, portfolio, live, out_dir)
    if args.submit:
        submit_items(client, items, args.round)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
