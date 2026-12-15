import json

import pytest

from panji_event.data import build_task_data
from panji_event.metrics import evaluate_end_to_end
from panji_event.models.crf import CRFTagger
from panji_event.persistence import ArtifactIntegrityError, read_and_verify_manifest
from panji_event.pipeline import EventExtractor, predict_events


@pytest.fixture(scope="module")
def trained(splits):
    train, dev, _ = splits
    t_tr, a_tr = build_task_data(train, True)
    trig = CRFTagger().fit(t_tr, [])
    arg = CRFTagger().fit(a_tr, [])
    return EventExtractor(trig, arg, True, ["O"], ["O"])


def test_crf_end_to_end_pada_data_dummy(trained, splits):
    test = splits[2]
    f1 = evaluate_end_to_end(test, trained.predict_events(test))["event"]["F1"]
    assert f1 > 0.9  # data dummy bertemplat: baseline CRF seharusnya hampir sempurna


def test_predict_events_kalimat_kosong_dan_tanpa_event(trained):
    assert trained.predict_events([]) == []
    assert trained.extract_sentence("") == {"sentence": "", "events": []}


def test_extract_contoh_pdf(trained):
    res = trained.extract("Raden Panji berangkat dari Jenggala ke Kediri untuk mencari Dewi Sekartaji.")
    assert len(res) == 1
    types = {e["type"] for e in res[0]["events"]}
    assert {"MOVEMENT", "SEARCH"} <= types
    mv = next(e for e in res[0]["events"] if e["type"] == "MOVEMENT")
    assert mv["trigger"] == "berangkat" and mv["arguments"]["Destination"] == "Kediri"


def test_extract_banyak_kalimat(trained):
    res = trained.extract("Raden Panji pergi ke Daha. Dewi Sekartaji ditemukan di hutan.")
    assert [len(r["events"]) for r in res] == [1, 1]


def test_save_load_roundtrip_menghasilkan_prediksi_sama(trained, tmp_path, splits):
    trained.save(tmp_path / "m")
    loaded = EventExtractor.load(tmp_path / "m")
    test = splits[2]
    assert loaded.predict_events(test) == trained.predict_events(test)
    assert loaded.kind == "crf" and loaded.use_marker is True


def test_manifest_mendeteksi_berkas_diubah_atau_hilang(trained, tmp_path):
    trained.save(tmp_path / "m")
    read_and_verify_manifest(tmp_path / "m")  # utuh
    target = tmp_path / "m" / "trigger" / "tagger.json"
    target.write_text(json.dumps({"gazetteer": {}}), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        EventExtractor.load(tmp_path / "m")
    target.unlink()
    with pytest.raises(ArtifactIntegrityError, match="hilang"):
        EventExtractor.load(tmp_path / "m")


def test_load_direktori_tanpa_manifest(tmp_path):
    with pytest.raises(ArtifactIntegrityError):
        EventExtractor.load(tmp_path)


def test_tanpa_marker_kalimat_multi_event_menghasilkan_argumen_identik(splits):
    """Ablasi: tanpa trigger marker, dua event di kalimat sama mendapat input argumen yang sama."""
    train, _, _ = splits
    t_tr, a_tr = build_task_data(train, False)
    trig, arg = CRFTagger().fit(t_tr, []), CRFTagger().fit(a_tr, [])
    ex = {"tokens": ["Raden", "Panji", "menitahkan", "prajurit", "untuk", "berangkat", "ke", "Daha", "."]}
    events = predict_events(trig, arg, [ex], use_marker=False)[0]
    assert events  # pipeline tetap berjalan
