import pytest

from panji_event.errors import analyze_errors
from panji_event.metrics import bio_to_spans, collapse, evaluate_end_to_end, iaa_report, set_prf, sl_scores


def test_bio_to_spans():
    assert bio_to_spans(["B-A", "I-A", "O", "B-B", "B-B", "I-C"]) == [
        ("A", 0, 2),
        ("B", 3, 4),
        ("B", 4, 5),
        ("C", 5, 6),
    ]
    assert bio_to_spans([]) == []


def test_collapse_menghapus_jenis_label():
    assert collapse([["B-MOVEMENT", "I-MOVEMENT", "O"]]) == [["B-X", "I-X", "O"]]


def test_sl_scores_span_level():
    gold = [["B-A", "I-A", "O", "B-B"]]
    pred = [["B-A", "O", "O", "B-B"]]  # span A terpotong -> salah; span B benar
    s = sl_scores(gold, pred)
    assert s["P"] == pytest.approx(0.5) and s["R"] == pytest.approx(0.5) and s["F1"] == pytest.approx(0.5)


def test_set_prf_kasus_batas():
    assert set_prf(set(), set())["F1"] == 0.0
    assert set_prf({1}, {1})["F1"] == 1.0
    r = set_prf({1, 2}, {2, 3})
    assert r["P"] == 0.5 and r["R"] == 0.5


def _ev(typ, trig, args):
    return {"type": typ, "trigger": trig, "args": args}


def test_evaluate_end_to_end():
    gold = [{"events": [_ev("MOVEMENT", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4)])]}]
    perfect = [[_ev("MOVEMENT", (1, 2), [("Destination", 3, 4), ("Agent", 0, 1)])]]  # urutan argumen bebas
    assert evaluate_end_to_end(gold, perfect)["event"]["F1"] == 1.0

    missing_arg = [[_ev("MOVEMENT", (1, 2), [("Agent", 0, 1)])]]
    r = evaluate_end_to_end(gold, missing_arg)
    assert r["event"]["F1"] == 0.0  # event dianggap benar hanya bila SEMUA argumen sama
    assert r["trig_cls"]["F1"] == 1.0  # trigger+tipe tetap benar
    assert r["arg"]["P"] == 1.0 and r["arg"]["R"] == 0.5

    wrong_type = [[_ev("SEARCH", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4)])]]
    r = evaluate_end_to_end(gold, wrong_type)
    assert r["trig"]["F1"] == 1.0 and r["trig_cls"]["F1"] == 0.0


def test_analyze_errors_kategori():
    ex = {
        "tokens": ["Panji", "pergi", "ke", "Daha", "."],
        "events": [_ev("MOVEMENT", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4)])],
    }
    kinds = lambda pred: set(analyze_errors([ex], [pred])["Jenis Error"])  # noqa: E731
    assert kinds([]) == {"Trigger tidak terdeteksi"}
    assert kinds([_ev("SEARCH", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4)])]) == {"Salah event type"}
    assert kinds([_ev("MOVEMENT", (1, 2), [("Agent", 0, 1)])]) == {"Argumen hilang"}
    assert kinds([_ev("MOVEMENT", (1, 2), [("Destination", 0, 1), ("Agent", 3, 4)])]) == {"Salah role"}
    assert kinds([_ev("MOVEMENT", (1, 2), [("Agent", 0, 1), ("Destination", 2, 4)])]) == {
        "Batas span argumen salah"
    }
    assert kinds([_ev("MOVEMENT", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4), ("Time", 4, 5)])]) == {
        "Argumen berlebih"
    }
    extra = [_ev("MOVEMENT", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4)]), _ev("SEARCH", (0, 1), [])]
    assert kinds(extra) == {"Event palsu (trigger berlebih)"}
    perfect = [_ev("MOVEMENT", (1, 2), [("Agent", 0, 1), ("Destination", 3, 4)])]
    assert analyze_errors([ex], [perfect]).empty


def test_iaa_report_identik_dan_beda(rows):
    same = iaa_report(rows, rows)
    assert same["f1_event_penuh"] == 1.0 and same["kappa_trigger_token"] == 1.0
    other = [dict(r, events=r["events"][:-1]) for r in rows]  # annotator B menghapus event terakhir
    assert iaa_report(rows, other)["f1_event_penuh"] < 1.0
    with pytest.raises(ValueError):
        iaa_report(rows, rows[:-1])
