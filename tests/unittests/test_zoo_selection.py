from enum import Enum
from types import SimpleNamespace as Record

import pytest

from tests.end_to_end import zoo
from tests.end_to_end.test_e2e import get_parametrized_values
from tests.end_to_end.utils import get_unsupported_reason


def config(*, inputs=1, layout="NCHW", parser="YOLO"):
    return Record(
        model=Record(
            inputs=[
                Record(layout=layout, shape=[1, 3, 224, 224]) for _ in range(inputs)
            ],
            heads=[Record(parser=parser)],
        )
    )


class Platform(str, Enum):
    RVC2 = "RVC2"
    RVC4 = "RVC4"


@pytest.fixture
def catalog():
    models = [Record(id="palm", slug="palm", team_slug="luxonis")]
    variants = [
        Record(id="small-old", variant_slug="128x128"),
        Record(id="small-new", variant_slug="128x128"),
        Record(id="large", variant_slug="192x192"),
        Record(id="empty", variant_slug="empty"),
    ]
    exports = {
        "RVC2": [
            Record(id="old", model_version_id="small-old", created=1, hash="a" * 32),
            Record(id="new", model_version_id="small-new", created=2, hash="b" * 32),
        ],
        "RVC4": [
            Record(
                id="large-export", model_version_id="large", created=3, hash="c" * 32
            )
        ],
    }
    for items in exports.values():
        for item in items:
            item.is_nn_archive = True
    configs = {item.id: config() for items in exports.values() for item in items}

    def instances(**kwargs):
        assert kwargs["is_public"] is True
        assert kwargs["status"] == "available"
        return exports[kwargs["platforms"][0].name]

    client = Record(
        models=Record(list_models=lambda **kwargs: models),
        variants=Record(list_variants=lambda **kwargs: variants),
        instances=Record(list_instances=instances, get_config=lambda id: configs[id]),
    )
    return client, configs


def test_selects_exact_exports_per_platform_and_deduplicates_versions(catalog):
    selected = zoo.get_models_by_platform(catalog[0], list(Platform), team="luxonis")
    assert selected == {
        "RVC2": ["luxonis/palm:128x128:" + "b" * 32],
        "RVC4": ["luxonis/palm:192x192:" + "c" * 32],
    }
    cases = get_parametrized_values(repr(selected), "", "both")
    assert [(case[1], case[3]) for case in cases] == [
        ("RVC2", selected["RVC2"][0]),
        ("RVC4", selected["RVC4"][0]),
    ]


def test_explicit_models_still_run_without_catalog_filtering():
    cases = get_parametrized_values("['missing:model']", "", "rvc4")
    assert [(case[1], case[3]) for case in cases] == [("RVC4", "missing:model")]


def test_release_selection_uses_available_platform_exports(catalog):
    assert zoo.get_models_by_platform(
        catalog[0],
        [Platform.RVC2],
        team="luxonis",
        release_models=["palm:128x128", "palm:empty"],
    ) == {"RVC2": ["luxonis/palm:128x128:" + "b" * 32]}


def test_parser_selection(catalog):
    assert zoo.get_models_by_platform(
        catalog[0], [Platform.RVC4], team="luxonis", parser="YOLO"
    )["RVC4"]
    with pytest.raises(ValueError, match="No eligible Zoo models"):
        zoo.get_models_by_platform(
            catalog[0], [Platform.RVC4], team="luxonis", parser="Classification"
        )


@pytest.mark.parametrize(
    "archive", [config(inputs=2), config(layout="NC"), config(parser="SSD")]
)
def test_known_camera_limitations_are_identified_before_device_execution(archive):
    assert get_unsupported_reason(Record(getConfig=lambda: archive))


def test_ssd_is_supported_by_native_parser_smoke_test():
    archive = Record(getConfig=lambda: config(parser="SSD"))
    assert get_unsupported_reason(archive, native_parsers=True) is None


def test_catalog_error_is_not_treated_as_missing_export(catalog):
    client, _ = catalog

    def fail(**kwargs):
        raise RuntimeError("Hub returned 500")

    client.instances.list_instances = fail
    with pytest.raises(RuntimeError, match="Hub returned 500"):
        zoo.get_models_by_platform(catalog[0], [Platform.RVC2], team="luxonis")


def test_invalid_archive_configuration_is_not_an_expected_exclusion():
    with pytest.raises(ValueError, match="must have inputs"):
        get_unsupported_reason(Record(getConfig=lambda: config(inputs=0)))


def test_catalog_limit_fails_instead_of_truncating(catalog, monkeypatch):
    monkeypatch.setattr(zoo, "LIST_LIMIT", 1)
    with pytest.raises(RuntimeError, match="incomplete model matrix"):
        zoo.get_models_by_platform(catalog[0], [Platform.RVC2], team="luxonis")


def test_raw_export_does_not_replace_an_available_nn_archive(catalog):
    client, _ = catalog
    original = client.instances.list_instances

    def list_instances(**kwargs):
        return original(**kwargs) + [
            Record(
                id="raw",
                model_version_id="small-new",
                created=9,
                hash="d" * 32,
                is_nn_archive=False,
            )
        ]

    client.instances.list_instances = list_instances
    assert zoo.get_models_by_platform(catalog[0], [Platform.RVC2], team="luxonis") == {
        "RVC2": ["luxonis/palm:128x128:" + "b" * 32]
    }
