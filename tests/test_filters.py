from __future__ import annotations

import pytest

from medina.errors import InvalidFilterError
from medina.filters import MetadataIndex

DOCS = [
    {"lang": "en", "year": 2019, "tags": ["nlp", "ir"], "draft": False},
    {"lang": "fr", "year": 2021, "tags": ["ir"]},
    {"lang": "en", "year": 2023.0, "score": "1"},
    {},
    {"lang": "ar", "year": "2020", "draft": True, "nested": {"a": 1}},
]


@pytest.fixture
def index() -> MetadataIndex:
    idx = MetadataIndex()
    for doc in DOCS:
        idx.add(doc)
    return idx


def match(index: MetadataIndex, flt: dict) -> list[int]:
    return [int(i) for i, ok in enumerate(index.evaluate(flt)) if ok]


@pytest.mark.parametrize(
    ("flt", "expected"),
    [
        ({"lang": "en"}, [0, 2]),
        ({"lang": {"$eq": "en"}}, [0, 2]),
        ({"tags": "ir"}, [0, 1]),
        ({"lang": {"$in": ["fr", "ar"]}}, [1, 4]),
        ({"lang": {"$ne": "en"}}, [1, 3, 4]),
        ({"lang": {"$nin": ["en", "fr"]}}, [3, 4]),
        ({"year": {"$gte": 2020}}, [1, 2]),
        ({"year": {"$gt": 2019, "$lt": 2023}}, [1]),
        ({"year": {"$lte": 2019}}, [0]),
        ({"year": 2023}, [2]),
        ({"draft": {"$exists": True}}, [0, 4]),
        ({"draft": {"$exists": False}}, [1, 2, 3]),
        ({"draft": False}, [0]),
        ({"score": "1"}, [2]),
        ({"score": 1}, []),
        ({"lang": "en", "year": {"$gt": 2020}}, [2]),
        ({"$or": [{"lang": "fr"}, {"draft": True}]}, [1, 4]),
        ({"$and": [{"tags": "ir"}, {"lang": "en"}]}, [0]),
        ({"$not": {"lang": "en"}}, [1, 3, 4]),
        ({"missing": "x"}, []),
        ({"missing": {"$gt": 1}}, []),
        ({}, [0, 1, 2, 3, 4]),
    ],
)
def test_filters(index: MetadataIndex, flt: dict, expected: list[int]) -> None:
    assert match(index, flt) == expected


@pytest.mark.parametrize(
    "flt",
    [
        {"$foo": 1},
        {"lang": {"$regex": "e.*"}},
        {"year": {"$gt": "2020"}},
        {"lang": ["en", "fr"]},
        {"lang": {"$in": "en"}},
        {"$or": []},
        {"$not": "x"},
        {"lang": None},
    ],
)
def test_invalid_filters_are_rejected(index: MetadataIndex, flt: dict) -> None:
    with pytest.raises(InvalidFilterError):
        index.evaluate(flt)


def test_non_mapping_filter(index: MetadataIndex) -> None:
    with pytest.raises(InvalidFilterError):
        index.evaluate(["lang"])  # type: ignore[arg-type]


def test_masks_cover_documents_added_later(index: MetadataIndex) -> None:
    assert index.evaluate({"lang": "en"}, size=8).tolist()[5:] == [False, False, False]
    assert index.evaluate({"year": {"$gte": 0}}, size=7).shape == (7,)
    assert index.fields == ["draft", "lang", "nested", "score", "tags", "year"]
    assert len(index) == 5
