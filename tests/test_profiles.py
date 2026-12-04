"""Profiles in the model, the detector, the server and the CLI (no language model is loaded).

  .venv/bin/python -I tests/test_profiles.py      (or .venv/bin/python -m pytest tests)
"""
import contextlib
import io
import os
import tempfile

import numpy as np

from detector.model import FPRS, INCONCLUSIVE, TIERS, StackedDetector
from detector.testing import fitted_stub_detector, synthetic_text

_CACHE = {}


def _stub():
    if "det" not in _CACHE:
        _CACHE["det"] = fitted_stub_detector()
    return _CACHE["det"]


def _profile_fixture():
    """Calibration fixture: a few polished student texts score very high (student writing sets the default), and
    school essays sit above the other humans in the bulk (so they bind the profile's 5% threshold)."""
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(-3, 1, 1500), rng.normal(-2, 1, 280), rng.normal(6, 0.5, 20), rng.normal(1, 1, 500),
              rng.normal(4, 1.5, 700)]
    y = np.r_[np.zeros(2300), np.ones(700)].astype(int)
    src = np.array(["other"] * 1500 + ["student_academic"] * 300 + ["ELLIPSE-Corpus"] * 500 + ["ai"] * 700)
    n = len(s)
    w = np.ones(n)
    d = StackedDetector([], [])
    essays = (y == 0) & (src == "ELLIPSE-Corpus")
    d.set_calibration(s, y, y == 0, w, references={"student writing": (y == 0) & (src == "student_academic"),
                                                    "school essays": essays},
                      profiles={"school_essay": {"school essays": essays}})
    return d


def test_profile_thresholds():
    d = _profile_fixture()
    assert all(d.threshold_source[f] == "student writing" for f in FPRS)
    assert d.profile_source["school_essay"][0.05] == "school essays"
    assert set(d.profile_source["school_essay"].values()) <= {"school essays", "all training humans"}
    for f in FPRS:
        assert d.profile_thresholds["school_essay"][f] < d.thresholds[f]
    assert d.thresholds_for(None) is d.thresholds and d.thresholds_for("") is d.thresholds
    assert d.thresholds_for("default") is d.thresholds
    assert d.thresholds_for("school_essay") is d.profile_thresholds["school_essay"]
    try:
        d.thresholds_for("college")
        raise AssertionError("unknown profile accepted")
    except ValueError as e:
        assert "unknown profile 'college'" in str(e) and "school_essay" in str(e)
    # verdict tiers follow the profile's thresholds
    t, tp = d.thresholds, d.profile_thresholds["school_essay"]
    x = (tp[0.01] + t[0.05]) / 2 if tp[0.01] < t[0.05] else tp[0.01] + 1e-6
    assert d.verdict(x, "school_essay") in TIERS[:2]
    assert d.verdict(x, None) in (INCONCLUSIVE, "likely human-written", TIERS[2])
    assert d.verdict(None) == "insufficient text"
    assert d.verdict(t[0.001] + 1) == TIERS[0]
    assert d.profiles() == ["default", "school_essay"]


def test_detector_applies_profile():
    from detector.api import AIDetector
    det, sc, _, _ = _stub()
    d = AIDetector(model=det, scorer=sc)
    rng = np.random.default_rng(3)
    text = " ".join(synthetic_text(rng, 1) for _ in range(4))
    r0 = d.analyze(text)
    r1 = d.analyze(text, profile="school_essay")
    assert r0["profile"] == "default" and r1["profile"] == "school_essay"
    assert r0["logit"] == r1["logit"]
    assert r1["thresholds"] == {str(f): det.profile_thresholds["school_essay"][f] for f in FPRS}
    assert r1["verdict"] == det.verdict(r1["logit"], "school_essay")
    try:
        d.analyze(text, profile="college")
        raise AssertionError("unknown profile accepted")
    except ValueError:
        pass
    short = d.analyze("tiny", profile="school_essay")
    assert short["verdict"] == "insufficient text" and short["profile"] == "school_essay" and short["model"]


def test_server_profile():
    from fastapi.testclient import TestClient

    import detector.server as server
    from detector.api import AIDetector
    det, sc, _, _ = _stub()
    server._det["det"] = AIDetector(model=det, scorer=sc)
    try:
        c = TestClient(server.app)
        rng = np.random.default_rng(4)
        text = " ".join(synthetic_text(rng, 0) for _ in range(4))
        for prof in (None, "default", "school_essay"):
            r = c.post("/api/analyze", json={"text": text, "profile": prof})
            assert r.status_code == 200, r.text
            assert r.json()["profile"] == (prof or "default")
        r = c.post("/api/analyze", json={"text": text, "profile": "college"})
        assert r.status_code == 400 and "unknown profile" in r.json()["error"]
        server._det["det"].analyze = lambda *a, **k: 1 / 0
        r = c.post("/api/analyze", json={"text": text})
        assert r.status_code == 500 and "ZeroDivisionError" in r.json()["error"]
        assert c.get("/").status_code == 200 and "Writing type" in c.get("/").text
    finally:
        server._det.clear()


def test_cli_profile():
    import sys

    import detector.cli as cli
    det, sc, _, _ = _stub()

    class Stub:
        calls = []

        def __init__(self, bundle, device=None):
            self.model = det

        def analyze(self, text, sentences=True, explain=False, profile=None):
            Stub.calls.append(profile)
            return {"logit": None, "verdict": "insufficient text", "n_prose_words": 1, "profile": profile}

    saved_cls, saved_argv = cli.AIDetector, sys.argv
    cli.AIDetector = Stub
    try:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.txt")
            open(p, "w").write("hello")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                cli.main(["--profile", "school_essay", p])
                cli.main(["--profile", "default", "--json", p])
            assert Stub.calls == ["school_essay", "default"]
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    cli.main(["--profile", "college", p])
                    raise AssertionError("unknown profile accepted")
                except SystemExit as e:
                    assert e.code == 2
            assert "unknown profile" in err.getvalue() and Stub.calls == ["school_essay", "default"]
    finally:
        cli.AIDetector, sys.argv = saved_cls, saved_argv


def test_bundle_roundtrip():
    from detector.model import load_bundle, save_bundle
    det, _, _, _ = _stub()
    with tempfile.TemporaryDirectory() as d:
        fp = save_bundle(det, d, report={"x": np.float64(1.5)})
        det2, fp2 = load_bundle(d)
        assert fp == fp2 and len(fp) == 16 and open(os.path.join(d, "fingerprint.txt")).read().strip() == fp
        assert det2.thresholds == det.thresholds and det2.feat_names == det.feat_names


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_server_access(monkeypatch):
    """Remote use through Tailscale Serve: only the listed logins, never Funnel, size limit."""
    from fastapi.testclient import TestClient

    import detector.server as server
    from detector.api import AIDetector
    det, sc, _, _ = _stub()
    server._det["det"] = AIDetector(model=det, scorer=sc)
    try:
        c = TestClient(server.app)
        text = " ".join(synthetic_text(np.random.default_rng(5), 0) for _ in range(4))
        assert c.post("/api/analyze", json={"text": text}).status_code == 200  # no user list: open as before
        monkeypatch.setenv("AIDETECTOR_TAILSCALE_USERS", "me@example.com")
        ok = {"Tailscale-User-Login": "Me@Example.com"}
        assert c.post("/api/analyze", json={"text": text}, headers=ok).status_code == 200
        assert c.get("/", headers=ok).status_code == 200
        assert c.post("/api/analyze", json={"text": text},
                      headers={"Tailscale-User-Login": "someone@else.org"}).status_code == 403
        assert c.post("/api/analyze", json={"text": text}).status_code == 403  # no Tailscale identity
        assert c.post("/api/analyze", json={"text": text},
                      headers={**ok, "Tailscale-Funnel-Request": "?1"}).status_code == 403
        monkeypatch.setenv("AIDETECTOR_MAX_CHARS", "100")
        assert c.post("/api/analyze", json={"text": text}, headers=ok).status_code == 413
        assert c.get("/docs", headers=ok).status_code == 404
    finally:
        server._det.clear()
