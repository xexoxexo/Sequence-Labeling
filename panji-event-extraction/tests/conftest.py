import pytest

from panji_event.data import build_task_data, convert_corpus, group_split, label_list
from panji_event.dummy import make_dummy_corpus


@pytest.fixture(scope="session")
def rows():
    return make_dummy_corpus(n_sentences=160, per_story=8, seed=1)


@pytest.fixture(scope="session")
def examples(rows):
    return convert_corpus(rows)


@pytest.fixture(scope="session")
def splits(examples):
    return group_split(examples, (0.7, 0.15, 0.15), seed=1)


@pytest.fixture(scope="session")
def labels(examples):
    trig, arg = build_task_data(examples, True)
    return label_list(trig), label_list(arg)


PDF_RECORD = {
    "text": "Raden Panji berangkat dari Jenggala ke Kediri untuk mencari Dewi Sekartaji.",
    "events": [
        {
            "trigger": "berangkat",
            "event_type": "MOVEMENT",
            "arguments": [
                {"text": "Raden Panji", "role": "Agent"},
                {"text": "Jenggala", "role": "Source"},
                {"text": "Kediri", "role": "Destination"},
                {"text": "mencari Dewi Sekartaji", "role": "Purpose"},
            ],
        },
        {
            "trigger": "mencari",
            "event_type": "SEARCH",
            "arguments": [
                {"text": "Raden Panji", "role": "Agent"},
                {"text": "Dewi Sekartaji", "role": "Theme"},
            ],
        },
    ],
}


@pytest.fixture()
def pdf_record():
    return PDF_RECORD
