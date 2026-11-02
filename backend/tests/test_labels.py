"""Label-order contract: folder names must map to the paper's class indices."""

from app import config


def test_brain_order_is_canonical():
    # Sorted folder names would be glioma, meningioma, notumor, pituitary --
    # which swaps the last two. Config order is the paper's order.
    assert config.label_names("brain_tumor") == [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor",
    ]


def test_label_index_matches_softmax_position():
    assert config.label_index("brain_tumor", "pituitary") == 2
    assert config.label_index("brain_tumor", "notumor") == 3
    assert config.label_index("kidney_disease", "Tumor") == 3
    assert config.label_index("router", "kidney") == 3


def test_unknown_class_raises():
    try:
        config.label_index("brain_tumor", "stroke")
    except KeyError as exc:
        assert "stroke" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected KeyError")


def test_every_disease_class_has_a_display_name():
    for name, meta in config.DISEASES.items():
        assert config.label_names(name) == meta["classes"]
        for cls in meta["classes"]:
            assert cls in meta["display"], f"{name}: missing display for {cls}"
        for healthy in meta["healthy"]:
            assert healthy in meta["classes"]


def test_router_covers_every_organ_and_specialist():
    assert config.label_names("router") == config.ORGANS
    for organ, meta in config.ORGAN_META.items():
        assert meta["specialist"] in config.DISEASES
        assert config.DISEASES[meta["specialist"]]["organ"] == organ


def test_artifact_paths_follow_naming_scheme():
    assert config.model_path("router").name == "router.h5"
    assert config.metrics_path("pneumonia").name == "pneumonia_metrics.json"
