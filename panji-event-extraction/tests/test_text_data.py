import json

import pytest

from panji_event.data import (
    DataFormatError,
    build_task_data,
    convert_example,
    count_annotations,
    group_split,
    load_jsonl,
    make_arg_instance,
    make_trigger_instance,
    spans_to_bio,
    validate_record,
)
from panji_event.text import find_all, split_sentences, tokenize


def test_tokenize_memisahkan_tanda_baca_dan_menjaga_kata_berhubung():
    assert tokenize("Raden Panji pergi ke Kediri.") == ["Raden", "Panji", "pergi", "ke", "Kediri", "."]
    assert tokenize("anak-anak berlari") == ["anak-anak", "berlari"]


def test_tokenize_dengan_peta_ejaan():
    assert tokenize("Dia tjari Panji", {"tjari": "cari"}) == ["Dia", "cari", "Panji"]


def test_find_all_tidak_peka_huruf_besar():
    assert find_all(["Raden", "panji", "PANJI"], ["panji"]) == [1, 2]
    assert find_all(["a"], []) == []


def test_split_sentences():
    assert split_sentences("Panji pergi. Sekartaji menunggu! Apakah tiba?") == [
        "Panji pergi.",
        "Sekartaji menunggu!",
        "Apakah tiba?",
    ]


def test_spans_to_bio_dan_konflik():
    tags, conflicts = spans_to_bio(5, [("A", 0, 2), ("B", 1, 3), ("C", 3, 4)])
    assert tags == ["B-A", "I-A", "O", "B-C", "O"]
    assert conflicts == 1  # span B menabrak A


def test_convert_example_contoh_pdf(pdf_record):
    ex = convert_example(pdf_record)
    assert ex["warnings"] == []
    t = ex["tokens"]
    mv, sr = ex["events"]
    assert mv["type"] == "MOVEMENT" and t[mv["trigger"][0]] == "berangkat"
    assert sr["type"] == "SEARCH" and t[sr["trigger"][0]] == "mencari"
    roles = {r: " ".join(t[s:e]) for r, s, e in mv["args"]}
    assert roles == {
        "Agent": "Raden Panji",
        "Source": "Jenggala",
        "Destination": "Kediri",
        "Purpose": "mencari Dewi Sekartaji",
    }


def test_convert_example_mencatat_warning_dan_memilih_kemunculan_terdekat():
    ex = convert_example(
        {
            "text": "Panji pergi ke Daha. Panji tiba di Daha.",
            "events": [
                {
                    "trigger": "tiba",
                    "event_type": "MOVEMENT",
                    "arguments": [
                        {"text": "Panji", "role": "Agent"},
                        {"text": "Hutan", "role": "Destination"},
                    ],
                }
            ],
        }
    )
    assert len(ex["warnings"]) == 1 and "Hutan" in ex["warnings"][0]
    role, s, e = ex["events"][0]["args"][0]
    assert (s, e) == (5, 6)  # 'Panji' kedua (terdekat dengan trigger 'tiba'), bukan yang pertama


def test_trigger_instance_multi_token():
    ex = convert_example(
        {
            "text": "Panji berganti nama di Daha.",
            "events": [{"trigger": "berganti nama", "event_type": "DISGUISE", "arguments": []}],
        }
    )
    assert make_trigger_instance(ex)["labels"] == ["O", "B-DISGUISE", "I-DISGUISE", "O", "O", "O"]


def test_arg_instance_dengan_marker_memetakan_indeks(pdf_record):
    ex = convert_example(pdf_record)
    ev = ex["events"][0]
    inst = make_arg_instance(ex["tokens"], ev["trigger"], ev["type"], True, ev["args"])
    assert inst["tokens"][inst["trig"][0] - 1] == "[TRG]" and inst["tokens"][inst["trig"][1]] == "[/TRG]"
    assert inst["labels"][0] == "B-Agent" and inst["labels"][1] == "I-Agent"
    assert [t for t, i in zip(inst["tokens"], inst["orig_idx"], strict=True) if i == -1] == [
        "[TRG]",
        "[/TRG]",
    ]
    # indeks asli konsisten: token pada orig_idx == token kalimat asli
    for tok, i in zip(inst["tokens"], inst["orig_idx"], strict=True):
        if i >= 0:
            assert tok == ex["tokens"][i]


def test_arg_instance_tanpa_marker_tidak_menyisipkan_token(pdf_record):
    ex = convert_example(pdf_record)
    ev = ex["events"][1]
    inst = make_arg_instance(ex["tokens"], ev["trigger"], ev["type"], False, ev["args"])
    assert inst["tokens"] == ex["tokens"]


def test_build_task_data_satu_instans_argumen_per_event(examples):
    trig, arg = build_task_data(examples, True)
    assert len(trig) == len(examples)
    assert len(arg) == sum(len(e["events"]) for e in examples)


def test_group_split_tidak_bocor_antar_cerita(examples):
    train, dev, test = group_split(examples, (0.7, 0.15, 0.15), seed=3)
    g = lambda xs: {e["doc_id"] for e in xs}  # noqa: E731
    assert not (g(train) & g(dev)) and not (g(train) & g(test)) and not (g(dev) & g(test))
    assert len(train) + len(dev) + len(test) == len(examples)
    assert len(train) > len(dev) and len(train) > len(test)


def test_group_split_butuh_minimal_tiga_cerita():
    ex = [{"doc_id": "a"}, {"doc_id": "b"}]
    with pytest.raises(ValueError):
        group_split(ex)


@pytest.mark.parametrize(
    "rec",
    [
        {},
        {"text": ""},
        {"text": "x", "events": "bukan list"},
        {"text": "x", "events": [{"trigger": "a"}]},
        {"text": "x", "events": [{"trigger": "a", "event_type": "T", "arguments": [{"text": "b"}]}]},
    ],
)
def test_validate_record_menolak_format_salah(rec):
    with pytest.raises(DataFormatError):
        validate_record(rec, "uji")


def test_load_jsonl_pesan_error_menyebut_baris(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"text": "Panji pergi.", "events": []}) + "\n{rusak\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match=r":2:"):
        load_jsonl(p)


def test_load_jsonl_berkas_kosong(tmp_path):
    p = tmp_path / "kosong.jsonl"
    p.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DataFormatError):
        load_jsonl(p)


def test_count_annotations(pdf_record):
    assert count_annotations([pdf_record]) == 2 + 4 + 2
