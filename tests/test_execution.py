import numpy as np
import pandas as pd
import pytest

from alpha_research.execution import (Cadence, PortfolioEntry, already_submitted, round_is_open, run_portfolio,
                                      submit_items, validate_predictions, wait_for_round)


class FakeClient:
    def __init__(self, sequence, submitted=None):
        self.seq = list(sequence)
        self.submitted_models = set(submitted or [])
        self.calls = []

    def cadence(self):
        c = self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]
        return c

    def download_live(self, output_path):
        return output_path

    def submission_status(self, model_id, window):
        return {"submissions": [{"submitted": True}] if model_id in self.submitted_models else []}

    def submit(self, model_id, predictions_path, pkl_path, client_label):
        self.calls.append((model_id, client_label))
        return {"upload_id": "x"}


def test_round_is_open_logic():
    assert round_is_open(Cadence("round_2", "round_2", False), "round_2")
    assert not round_is_open(Cadence("round_2", "round_2", True), "round_2")
    assert not round_is_open(Cadence("build", None, True), "round_1")
    assert not round_is_open(Cadence.from_dict({"phase": "round_1", "open_window": "round_1", "intake_fenced": False}), "round_2")


def test_validate_predictions():
    idx = pd.Index(["a", "b", "c"], name="id")
    good = pd.DataFrame({"prediction": [0.1, 0.5, 0.9]}, index=idx)
    assert validate_predictions(good, idx) == []
    assert "index" in validate_predictions(good, pd.Index(["a", "b", "d"]))[0]
    assert any("NaN" in p for p in validate_predictions(good.assign(prediction=[0.1, np.nan, 0.9]), idx))
    assert any("[0, 1]" in p for p in validate_predictions(good.assign(prediction=[0.1, 1.5, 0.9]), idx))
    assert any("constant" in p for p in validate_predictions(good.assign(prediction=[0.5, 0.5, 0.5]), idx))


def test_duplicate_guard():
    assert already_submitted({"submissions": [{"accepted": True}]})
    assert already_submitted({"entries": [{"upload_id": "u"}]})
    assert not already_submitted({"submissions": []})
    assert not already_submitted({})


def test_wait_for_round_polls_until_open():
    client = FakeClient([{"phase": "build", "open_window": None, "intake_fenced": True},
                         {"phase": "round_1", "open_window": "round_1", "intake_fenced": True},
                         {"phase": "round_1", "open_window": "round_1", "intake_fenced": False}])
    sleeps = []
    cad = wait_for_round(client, "round_1", poll_seconds=1, sleep=sleeps.append, log=lambda s: None)
    assert cad.open_window == "round_1" and len(sleeps) == 2
    with pytest.raises(TimeoutError):
        wait_for_round(FakeClient([{"phase": "build", "open_window": None, "intake_fenced": True}]), "round_1",
                       max_polls=3, sleep=lambda s: None, log=lambda s: None)


def test_run_portfolio_and_submit_with_duplicate_guard(tmp_path):
    pytest.importorskip("pyarrow", reason="Parquet integration requires PyArrow")
    live = pd.DataFrame({"exped": ["e"] * 4, "feature_000": [1.0, 2, 3, 4]}, index=pd.Index(list("abcd"), name="id"))

    def fake_load(path):
        return lambda df: (df["feature_000"] / 4).to_frame("prediction")

    port = [PortfolioEntry("m1", "id-1", "m1.pkl"), PortfolioEntry("m2", "id-2", "m2.pkl")]
    items = run_portfolio(fake_load, port, live, str(tmp_path))
    assert len(items) == 2 and all(p.endswith(".parquet") for _, p in items)
    client = FakeClient([{"phase": "round_1", "open_window": "round_1", "intake_fenced": False}], submitted=["id-1"])
    out = submit_items(client, items, "round_1", log=lambda s: None)
    assert out == {"m1": "skipped_duplicate", "m2": "submitted"}
    assert client.calls == [("id-2", "m2_round_1")]
    # a fenced round aborts before anything is sent
    fenced = FakeClient([{"phase": "round_1", "open_window": "round_1", "intake_fenced": True}])
    with pytest.raises(RuntimeError):
        submit_items(fenced, items, "round_1", log=lambda s: None)
    # invalid artifact output is refused
    with pytest.raises(ValueError):
        run_portfolio(lambda p: (lambda df: pd.DataFrame({"p": [2.0] * 4}, index=df.index)), port[:1], live, str(tmp_path))


def test_submission_rechecks_round_boundary():
    opened = {"phase": "round_1", "open_window": "round_1", "intake_fenced": False}
    closed = {"phase": "round_1", "open_window": "round_1", "intake_fenced": True}
    client = FakeClient([opened, opened, closed])
    items = [(PortfolioEntry("a", "a", "a.pkl"), "a.parquet"),
             (PortfolioEntry("b", "b", "b.pkl"), "b.parquet")]
    result = submit_items(client, items, "round_1", log=lambda _: None)
    assert result == {"a": "submitted", "b": "failed:round changed or fenced"}
    assert client.calls == [("a", "a_round_1")]


def test_status_failure_does_not_submit():
    class BrokenStatus(FakeClient):
        def submission_status(self, model_id, window):
            raise ConnectionError("unavailable")
    client = BrokenStatus([{"phase": "round_1", "open_window": "round_1", "intake_fenced": False}])
    assert submit_items(client, [(PortfolioEntry("a", "a", "a.pkl"), "a.parquet")], "round_1",
                        log=lambda _: None) == {"a": "failed:duplicate status unavailable"}
    assert client.calls == []
