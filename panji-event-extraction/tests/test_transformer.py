"""Uji jalur transformer dengan BERT mini lokal (tanpa unduhan).

Dilewati bila torch/transformers tidak terpasang.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchcrf")
tokenizers = pytest.importorskip("tokenizers")

from transformers import BertConfig, BertModel, PreTrainedTokenizerFast  # noqa: E402

from panji_event.config import TrainConfig  # noqa: E402
from panji_event.data import build_task_data  # noqa: E402
from panji_event.metrics import evaluate_end_to_end  # noqa: E402
from panji_event.models.transformer import SeqTaggerNet, TransformerTagger, collate, encode_words  # noqa: E402
from panji_event.pipeline import EventExtractor  # noqa: E402
from panji_event.text import TRG_CLOSE, TRG_OPEN  # noqa: E402

HOLD_OUT = {
    "sekartaji",
    "candrakirana",
    "jenggala",
    "menitahkan",
    "pertapaan",
}  # dipaksa terpecah jadi subword


def make_tokenizer(examples):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    words = {t.lower() for ex in examples for t in ex["tokens"]} - HOLD_OUT
    letters = list("abcdefghijklmnopqrstuvwxyz")
    vocab_list = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        *letters,
        *("##" + c for c in letters),
        ".",
        ",",
        *sorted(words),
    ]
    vocab = {t: i for i, t in enumerate(dict.fromkeys(vocab_list))}
    tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def tiny_encoder(vocab_size):
    return BertModel(
        BertConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
        )
    )


@pytest.fixture(scope="module")
def tok(examples):
    return make_tokenizer(examples)


def new_tagger(labels, tok, use_crf, epochs=1, seed=0):
    torch.manual_seed(seed)
    from copy import deepcopy

    t = deepcopy(tok)
    params = TrainConfig(epochs=epochs, batch_size=16, lr=3e-3, head_lr=3e-3, patience=100, max_len=64)
    return TransformerTagger(
        labels, use_crf=use_crf, params=params, tokenizer=t, encoder=tiny_encoder(500), device="cpu"
    )


def test_encode_words_menyelaraskan_subword_dan_marker(tok, labels, examples):
    tagger = new_tagger(labels[1], tok, False)
    words = ["Dewi", "Sekartaji", TRG_OPEN, "berangkat", TRG_CLOSE, "ke", "Daha", "."]
    labs = ["B-Agent", "I-Agent", "O", "O", "O", "O", "B-Destination", "O"]
    e = encode_words(tagger.tok, words, labs, tagger.l2i, 64)
    pieces = tagger.tok.convert_ids_to_tokens(e["input_ids"])
    assert len(e["word_idx"]) == len(words)  # setiap kata punya tepat satu subtoken pertama
    assert pieces.count(TRG_OPEN) == 1 and pieces.count(TRG_CLOSE) == 1  # marker tidak terpecah
    assert len(pieces) > len(words) + 2  # 'Sekartaji' terpecah -> ada subword tambahan
    assert sum(1 for x in e["labels"] if x != -100) == len(words)
    decoded = [tagger.labels[x] for x in e["labels"] if x != -100]
    assert decoded == labs


def test_encode_words_memotong_tanpa_error(tok, labels):
    tagger = new_tagger(labels[0], tok, False)
    words = ["Panji"] * 200
    e = encode_words(tagger.tok, words, ["O"] * 200, tagger.l2i, 16)
    assert len(e["input_ids"]) == 16 and len(e["word_idx"]) < 200


@pytest.mark.parametrize("use_crf", [False, True])
def test_forward_backward_dan_panjang_prediksi(tok, labels, splits, use_crf):
    train = splits[0]
    t_tr, _ = build_task_data(train[:6], True)
    tagger = new_tagger(labels[0], tok, use_crf)
    enc = [e for e in tagger._encode(t_tr) if any(e["first_mask"])]
    batch = collate(enc, tagger.tok.pad_token_id)
    out = tagger.net(**batch)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(len(p) == len(e["word_idx"]) for p, e in zip(out["pred"], enc, strict=True))
    assert all(0 <= i < len(labels[0]) for p in out["pred"] for i in p)


def test_predict_selalu_sepanjang_kata(tok, labels):
    tagger = new_tagger(labels[0], tok, False)
    insts = [
        {"tokens": ["Panji", "pergi", "ke", "Daha", "."]},
        {"tokens": ["Sekartaji"]},
        {"tokens": ["a"] * 100},
    ]
    preds = tagger.predict(insts)
    assert [len(p) for p in preds] == [5, 1, 100]
    assert all(lab in labels[0] for p in preds for lab in p)


@pytest.mark.parametrize("use_crf", [False, True])
def test_model_bisa_belajar_dan_roundtrip_simpan_muat(tok, labels, splits, tmp_path, use_crf):
    train, dev, test = splits
    t_tr, a_tr = build_task_data(train, True)
    t_dv, a_dv = build_task_data(dev, True)
    trig = new_tagger(labels[0], tok, use_crf, epochs=25).fit(t_tr, t_dv)
    arg = new_tagger(labels[1], tok, use_crf, epochs=25).fit(a_tr, a_dv)
    ex = EventExtractor(trig, arg, True, labels[0], labels[1])
    f1 = evaluate_end_to_end(test, ex.predict_events(test))["event"]["F1"]
    assert f1 > 0.3, f"model mini seharusnya belajar sesuatu pada data dummy (F1={f1:.3f})"

    ex.save(tmp_path / "m")
    loaded = EventExtractor.load(tmp_path / "m")  # tanpa akses jaringan: encoder dibangun dari config
    assert loaded.kind == "transformer"
    assert loaded.predict_events(test) == ex.predict_events(test)
    assert isinstance(loaded.trigger_tagger.net.encoder, BertModel)


def test_dukungan_resize_embedding_untuk_marker(tok, labels):
    t = new_tagger(labels[0], tok, False)
    assert t.net.encoder.get_input_embeddings().num_embeddings == len(t.tok)
    assert t.tok.convert_tokens_to_ids(TRG_OPEN) != t.tok.unk_token_id


def test_seqtaggernet_menolak_encoder_tanpa_config():
    class Bad(torch.nn.Module):
        pass

    with pytest.raises(AttributeError):
        SeqTaggerNet(Bad(), 3)


def test_cli_train_transformer_end_to_end_dan_api(tok, tmp_path, monkeypatch):
    """Jalur penuh: panji-train (transformer) -> artefak -> muat -> API. Unduhan HF disimulasikan."""
    from copy import deepcopy

    from transformers import AutoModel, AutoTokenizer

    from panji_event import train as train_cli

    orig_tok, orig_model = AutoTokenizer.from_pretrained, AutoModel.from_pretrained
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        staticmethod(
            lambda name, *a, **k: deepcopy(tok) if name == "tiny-model" else orig_tok(name, *a, **k)
        ),
    )
    monkeypatch.setattr(
        AutoModel,
        "from_pretrained",
        staticmethod(
            lambda name, *a, **k: tiny_encoder(500) if name == "tiny-model" else orig_model(name, *a, **k)
        ),
    )
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "train: {epochs: 3, batch_size: 16, lr: 3.0e-3, head_lr: 3.0e-3, patience: 5, max_len: 64}\n"
        "experiments:\n"
        "  - {name: crf, kind: crf}\n"
        "  - {name: tiny-softmax, kind: transformer, model: tiny-model, use_crf: false}\n"
        "  - {name: tiny-crf, kind: transformer, model: tiny-model, use_crf: true, use_marker: false}\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    assert train_cli.main(["--config", str(cfg), "--dummy", "--output-dir", str(out)]) == 0

    import pandas as pd

    res = pd.read_csv(out / "results.csv", index_col=0)
    assert list(res.index) == ["crf", "tiny-softmax", "tiny-crf"]
    assert res.drop(columns=[]).notna().all().all()

    loaded = EventExtractor.load(out / "best_model")
    assert loaded.kind in {"crf", "transformer"}
    assert loaded.extract("Raden Panji pergi ke Daha.")[0]["sentence"] == "Raden Panji pergi ke Daha."

    # model transformer juga harus bisa disimpan, dimuat, dan dilayani API tanpa jaringan
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from panji_event.serving.api import create_app

    trig = new_tagger(["O", "B-MOVEMENT", "I-MOVEMENT"], tok, True)
    arg = new_tagger(["O", "B-Agent", "I-Agent"], tok, False)
    EventExtractor(trig, arg, True, ["O"], ["O"]).save(tmp_path / "tmodel")
    with fastapi_testclient.TestClient(create_app(str(tmp_path / "tmodel"))) as client:
        r = client.post("/v1/extract", json={"text": "Raden Panji pergi ke Daha."})
        assert r.status_code == 200 and r.json()["model_kind"] == "transformer"
