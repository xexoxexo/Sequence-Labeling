import json

import pytest

from panji_event import predict as predict_cli
from panji_event import train as train_cli
from panji_event.dummy import main as dummy_main


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    rc = train_cli.main(["--config", "configs/smoke.yaml", "--dummy", "--output-dir", str(out)])
    assert rc == 0
    return out


def test_train_cli_menghasilkan_artefak(run_dir):
    assert (run_dir / "results.csv").is_file()
    assert (run_dir / "error_analysis_best.csv").is_file()
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["data"]["dummy"] is True and info["best_experiment"] == "CRF (baseline)"
    assert info["split_sizes"]["test"] > 0 and "python" in info["environment"]
    assert (run_dir / "best_model" / "manifest.json").is_file()


def test_predict_cli(run_dir, capsys):
    rc = predict_cli.main(
        ["--model-dir", str(run_dir / "best_model"), "--text", "Raden Panji pergi ke Daha."]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sentences"][0]["events"][0]["type"] == "MOVEMENT"


def test_train_cli_gagal_jelas_bila_data_tidak_ada(tmp_path):
    with pytest.raises(SystemExit, match="tidak ditemukan"):
        train_cli.main(
            [
                "--config",
                "configs/smoke.yaml",
                "--data",
                str(tmp_path / "tidak_ada.jsonl"),
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )


def test_train_cli_menolak_data_dengan_banyak_warning(tmp_path):
    bad = tmp_path / "bad.jsonl"
    rec = {
        "doc_id": "d",
        "text": "Panji pergi.",
        "events": [
            {
                "trigger": "pergi",
                "event_type": "MOVEMENT",
                "arguments": [{"text": "TIDAK ADA", "role": "Agent"}],
            }
        ],
    }
    bad.write_text("\n".join(json.dumps(dict(rec, doc_id=f"d{i}")) for i in range(9)), encoding="utf-8")
    with pytest.raises(SystemExit, match="warning"):
        train_cli.main(
            ["--config", "configs/smoke.yaml", "--data", str(bad), "--output-dir", str(tmp_path / "o")]
        )


def test_dummy_cli_menulis_jsonl(tmp_path):
    out = tmp_path / "d.jsonl"
    assert dummy_main(["--out", str(out), "--n", "20"]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 20


# ------------------------------------------------------------------ API
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture(scope="module")
def client(run_dir):
    from fastapi.testclient import TestClient

    from panji_event.serving.api import create_app

    with TestClient(create_app(str(run_dir / "best_model"))) as c:
        yield c


def test_api_health_dan_ready(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["model_kind"] == "crf"


def test_api_extract(client):
    r = client.post(
        "/v1/extract", json={"text": "Raden Panji pergi ke Daha. Dewi Sekartaji ditemukan di hutan."}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["n_events"] == 2 and len(body["sentences"]) == 2
    assert body["sentences"][0]["events"][0]["arguments"]["Destination"] == "Daha"


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "x" * 100_000}, {"teks": "salah kunci"}])
def test_api_validasi_input(client, payload):
    assert client.post("/v1/extract", json=payload).status_code == 422


def test_api_tanpa_model_menjawab_503():
    from fastapi.testclient import TestClient

    from panji_event.serving.api import create_app

    with TestClient(create_app(None)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.post("/v1/extract", json={"text": "Panji pergi."}).status_code == 503


def test_api_gagal_cepat_bila_artefak_rusak(tmp_path):
    from fastapi.testclient import TestClient

    from panji_event.persistence import ArtifactIntegrityError
    from panji_event.serving.api import create_app

    with pytest.raises(ArtifactIntegrityError), TestClient(create_app(str(tmp_path))):
        pass
