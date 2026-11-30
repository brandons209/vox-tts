from __future__ import annotations

from pathlib import Path

import pytest

from vox_serve.catalog import Catalog, CatalogError

from .conftest import build_bundle


def test_scan_finds_every_bundle(models_dir: Path) -> None:
    catalog = Catalog.scan(models_dir)
    assert sorted(catalog.models) == ["model_a", "model_b"]
    assert catalog.resolve_scope(None).qualified_voices == [
        "model_a/only_a",
        "model_a/shared",
        "model_b/only_b",
        "model_b/shared",
    ]


def test_empty_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="no usable model bundles"):
        Catalog.scan(tmp_path)


def test_a_broken_bundle_is_skipped_not_fatal(models_dir: Path) -> None:
    """One bad bundle should not cost you the voices that do work."""
    (models_dir / "model_b" / "model.yaml").write_text("id: [unclosed\n")
    catalog = Catalog.scan(models_dir)
    assert sorted(catalog.models) == ["model_a"]


def test_duplicate_model_ids_keep_the_first(tmp_path: Path) -> None:
    root = tmp_path / "models"
    build_bundle(root, "first")
    dupe = build_bundle(root, "second")
    text = (dupe / "model.yaml").read_text().replace("id: second", "id: first")
    (dupe / "model.yaml").write_text(text)
    catalog = Catalog.scan(root)
    assert list(catalog.models) == ["first"]


def test_unknown_default_model_is_an_error(models_dir: Path) -> None:
    with pytest.raises(CatalogError, match="default model 'nope'"):
        Catalog.scan(models_dir, default_model="nope")


# -- resolution ------------------------------------------------------------


def test_both_defaults(catalog: Catalog) -> None:
    resolved = catalog.resolve()
    assert resolved.qualified_voice == "model_a/only_a"


def test_default_voice_absent_from_the_model_falls_back_to_its_own(models_dir: Path) -> None:
    catalog = Catalog.scan(models_dir, default_model="model_a", default_voice="only_b")
    assert catalog.resolve().qualified_voice == "model_a/shared"


def test_bare_voice_resolves_inside_the_default_model(catalog: Catalog) -> None:
    """`shared` exists in both bundles; model-first lookup makes it unambiguous."""
    assert catalog.resolve(voice="shared").qualified_voice == "model_a/shared"


def test_bare_voice_found_only_elsewhere_is_reachable(catalog: Catalog) -> None:
    assert catalog.resolve(voice="only_b").qualified_voice == "model_b/only_b"


def test_ambiguous_bare_voice_names_the_qualified_forms(tmp_path: Path) -> None:
    root = tmp_path / "models"
    build_bundle(root, "model_a", voices={"only_a": 5.0})
    build_bundle(root, "model_b", voices={"tie": 5.0})
    build_bundle(root, "model_c", voices={"tie": 5.0})
    catalog = Catalog.scan(root, default_model="model_a")
    with pytest.raises(CatalogError) as exc:
        catalog.resolve(voice="tie")
    assert exc.value.valid == ["model_b/tie", "model_c/tie"]


def test_qualified_voice(catalog: Catalog) -> None:
    assert catalog.resolve(voice="model_b/shared").qualified_voice == "model_b/shared"


def test_qualified_voice_conflicting_with_an_explicit_model(catalog: Catalog) -> None:
    with pytest.raises(CatalogError, match="belongs to model 'model_b'"):
        catalog.resolve(model="model_a", voice="model_b/shared")


def test_explicit_model_pins_the_search(catalog: Catalog) -> None:
    """Answering with another bundle's weights is worse than a 400."""
    with pytest.raises(CatalogError) as exc:
        catalog.resolve(model="model_a", voice="only_b")
    assert "has no voice 'only_b'" in str(exc.value)
    assert exc.value.valid == ["model_a/only_a", "model_a/shared"]


def test_explicit_model_without_a_voice_uses_its_own_default(catalog: Catalog) -> None:
    assert catalog.resolve(model="model_b").qualified_voice == "model_b/shared"


def test_stock_openai_model_names_map_to_the_default(catalog: Catalog) -> None:
    for name in ("tts-1", "tts-1-hd", "gpt-4o-mini-tts"):
        assert catalog.resolve(model=name).manifest.id == "model_a"


def test_configured_alias(models_dir: Path) -> None:
    catalog = Catalog.scan(models_dir, default_model="model_a", aliases={"house": "model_b"})
    assert catalog.resolve(model="house").manifest.id == "model_b"


def test_an_alias_over_an_engine_name_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An alias is applied first, so the engine stops being nameable."""
    root = tmp_path / "models"
    build_bundle(root, "idx_a", voices={"alpha": 5.0}, backend="indextts")
    with caplog.at_level("WARNING"):
        catalog = Catalog.scan(root, default_model="idx_a", aliases={"indextts": "idx_a"})
    assert "engine name" in caplog.text
    assert catalog.resolve(model="indextts").manifest.id == "idx_a"


def test_an_alias_over_a_bundle_id_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "models"
    build_bundle(root, "idx_a", voices={"alpha": 5.0}, backend="indextts")
    build_bundle(root, "idx_b", voices={"beta": 5.0}, backend="indextts")
    with caplog.at_level("WARNING"):
        Catalog.scan(root, default_model="idx_a", aliases={"idx_b": "idx_a"})
    assert "bundle id" in caplog.text


def test_unknown_model_lists_what_exists(catalog: Catalog) -> None:
    with pytest.raises(CatalogError) as exc:
        catalog.resolve(model="nope")
    assert exc.value.param == "model"
    assert "model_a" in exc.value.valid and "tts-1" in exc.value.valid


def test_unknown_voice_lists_what_exists(catalog: Catalog) -> None:
    with pytest.raises(CatalogError) as exc:
        catalog.resolve(voice="nope")
    assert exc.value.param == "voice"
    assert exc.value.valid == catalog.resolve_scope(None).qualified_voices


def test_constructing_with_no_models_is_an_error() -> None:
    with pytest.raises(CatalogError, match="no model bundles"):
        Catalog({})


# -- engine-wide scopes --------------------------------------------------------


def engines(tmp_path: Path) -> Catalog:
    """Two engines, with a voice name shared inside one of them.

    The second names a backend the registry does not know; the catalog is
    engine-agnostic, so the scope logic is exercised without a second engine
    existing.
    """
    root = tmp_path / "models"
    build_bundle(root, "idx_a", voices={"alpha": 5.0, "shared": 5.0}, backend="indextts")
    build_bundle(root, "idx_b", voices={"beta": 5.0, "shared": 5.0}, backend="indextts")
    build_bundle(root, "other_a", voices={"gamma": 5.0}, backend="other_engine")
    return Catalog.scan(root, default_model="idx_a")


def test_an_engine_name_resolves_across_its_bundles(tmp_path: Path) -> None:
    catalog = engines(tmp_path)
    assert catalog.resolve("indextts", "beta").qualified_voice == "idx_b/beta"
    assert catalog.resolve("indextts", "alpha").qualified_voice == "idx_a/alpha"


def test_the_default_model_breaks_a_tie_inside_an_engine(tmp_path: Path) -> None:
    """`shared` is in both indextts bundles; the default one wins, as it always has."""
    catalog = engines(tmp_path)
    assert catalog.resolve("indextts", "shared").qualified_voice == "idx_a/shared"


def test_a_qualified_voice_reaches_a_non_default_bundle_in_scope(tmp_path: Path) -> None:
    catalog = engines(tmp_path)
    assert catalog.resolve("indextts", "idx_b/shared").qualified_voice == "idx_b/shared"


def test_a_voice_from_another_engine_is_out_of_scope(tmp_path: Path) -> None:
    catalog = engines(tmp_path)
    with pytest.raises(CatalogError, match="which 'indextts' does not serve"):
        catalog.resolve("indextts", "other_a/gamma")
    with pytest.raises(CatalogError, match="unknown voice 'gamma'"):
        catalog.resolve("indextts", "gamma")


def test_an_engine_without_a_voice_uses_its_head_bundle(tmp_path: Path) -> None:
    catalog = engines(tmp_path)
    assert catalog.resolve("indextts").manifest.id == "idx_a"


def test_an_engine_with_no_bundles_is_not_a_model(tmp_path: Path) -> None:
    """Scopes come from the manifests loaded, not from the backend registry."""
    root = tmp_path / "models"
    build_bundle(root, "other_a", voices={"gamma": 5.0}, backend="other_engine")
    catalog = Catalog.scan(root, default_model="other_a")
    assert catalog.backends() == ["other_engine"]
    with pytest.raises(CatalogError, match="unknown model 'indextts'"):
        catalog.resolve("indextts", "gamma")


def test_a_bundle_id_wins_over_an_engine_of_the_same_name(tmp_path: Path) -> None:
    """Precedence, so adding engine names cannot change an existing deployment."""
    root = tmp_path / "models"
    build_bundle(root, "indextts", voices={"alpha": 5.0}, backend="indextts")
    build_bundle(root, "idx_b", voices={"beta": 5.0}, backend="indextts")
    catalog = Catalog.scan(root, default_model="indextts")
    # Pinned to the bundle, so a sibling's voice is refused rather than found.
    with pytest.raises(CatalogError, match="has no voice 'beta'"):
        catalog.resolve("indextts", "beta")


def test_an_engine_name_is_rejected_as_the_default_model(tmp_path: Path) -> None:
    """The service loads exactly this bundle, so it cannot be a set of them."""
    root = tmp_path / "models"
    build_bundle(root, "idx_a", voices={"alpha": 5.0}, backend="indextts")
    with pytest.raises(CatalogError, match="an engine name is not a bundle"):
        Catalog.scan(root, default_model="indextts")


def test_unknown_model_lists_engine_names_too(tmp_path: Path) -> None:
    catalog = engines(tmp_path)
    with pytest.raises(CatalogError) as exc:
        catalog.resolve("nope", "alpha")
    assert "indextts" in exc.value.valid
    assert "other_engine" in exc.value.valid


def test_scopes_cover_every_engine_present(tmp_path: Path) -> None:
    catalog = engines(tmp_path)
    scopes = {s.name: s for s in catalog.scopes()}
    assert sorted(scopes) == ["indextts", "other_engine"]
    assert scopes["indextts"].voice_names == ["alpha", "beta", "shared"]
    assert scopes["indextts"].head.id == "idx_a"
