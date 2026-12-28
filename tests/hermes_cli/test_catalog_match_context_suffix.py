"""A current provider's context-window variants must not trigger a provider switch."""

import pytest

from hermes_cli import models, models_detect


_PROVIDER = "test-plugin-provider"


@pytest.mark.parametrize(
    "wanted,catalog,expected",
    [
        pytest.param("claude-fable-5-2", ["claude-fable-5-2[1m]"], "claude-fable-5-2[1m]", id="bare"),
        pytest.param("X", ["X[1m]", "vendor/X", "X"], "X", id="exact-wins"),
        pytest.param("X", ["X[1m]", "vendor/X"], "vendor/X", id="vendor-exact-wins"),
        pytest.param("claude-opus-5", ["claude-opus-5-5[1m]"], None, id="not-a-prefix-match"),
        pytest.param("claude-opus-5", ["claude-opus-5-1m"], None, id="brackets-required"),
        pytest.param("x", ["vendor/X[1M]"], "vendor/X[1M]", id="vendor-and-case"),
        pytest.param("X", ["X[200k]", "vendor/X[1M]", "X[1m]"], "vendor/X[1M]", id="prefer-1m"),
        pytest.param("X", ["X[200K]", "vendor/X[2m]"], "X[200K]", id="first-other-variant"),
        pytest.param("X[1m]", ["X", "X[1m][200k]"], None, id="explicit-suffix-not-rewritten"),
        pytest.param("X[1m]", ["X", "vendor/X[1M]"], "vendor/X[1M]", id="explicit-suffix-exact"),
        pytest.param("X", [], None, id="empty-catalog"),
        pytest.param("X", ["Y[1m]"], None, id="no-match"),
    ],
)
def test_current_provider_catalog_match(monkeypatch, wanted, catalog, expected):
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: catalog if provider == _PROVIDER else [])

    assert models_detect.current_provider_catalog_match(wanted, _PROVIDER) == expected


def test_detect_provider_keeps_current_provider_for_context_variant(monkeypatch):
    served = "claude-fable-5-2[1m]"
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: [served] if provider == _PROVIDER else [])
    monkeypatch.setattr(models, "_find_openrouter_slug", lambda name: None)
    monkeypatch.setattr(models_detect, "provider_has_credentials", lambda provider: provider == "anthropic")

    assert models.detect_provider_for_model("claude-fable-5-2", _PROVIDER) == (_PROVIDER, served)


@pytest.mark.parametrize("live_raises", [True, False], ids=["live-raises", "live-empty"])
def test_detect_provider_uses_declared_context_variant_without_live_catalog(monkeypatch, live_raises):
    import providers
    from providers.base import ProviderProfile

    provider = "acme-sub"
    served = "claude-fable-5-2[1m]"
    profile = ProviderProfile(
        name=provider, auth_type="external_process",
        fallback_models=(served, "claude-opus-5-5[1m]", "claude-opus-5[1m]"),
    )

    def live_catalog(_provider):
        if live_raises:
            raise OSError("live catalog unavailable")
        return []

    monkeypatch.setattr(models, "cached_provider_model_ids", live_catalog)
    monkeypatch.setattr(providers, "get_provider_profile", {provider: profile}.get)
    monkeypatch.setattr(models, "_find_openrouter_slug", lambda name: None)
    monkeypatch.setattr(models_detect, "provider_has_credentials", lambda pid: pid == "anthropic")

    assert models.detect_provider_for_model("claude-fable-5-2", provider) == (provider, served)


@pytest.mark.parametrize("wanted,live,declared,expected", [
    pytest.param("claude-opus-5", [], ("claude-opus-5-5[1m]",), None, id="not-a-prefix-match"),
    pytest.param("X", ["Y"], ("X",), None, id="live-not-mixed-with-declared"),
    pytest.param("X", [], ("X[1m]", "vendor/X", "X"), "X", id="declared-exact-wins"),
    pytest.param("X", [], ("X[1m]", "vendor/X"), "vendor/X", id="declared-vendor-exact-wins"),
])
def test_declared_catalog_matching(monkeypatch, wanted, live, declared, expected):
    import providers
    from providers.base import ProviderProfile

    profile = ProviderProfile(name=_PROVIDER, auth_type="external_process", fallback_models=declared)
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: live)
    monkeypatch.setattr(providers, "get_provider_profile", {_PROVIDER: profile}.get)

    assert models_detect.current_provider_catalog_match(wanted, _PROVIDER) == expected


def test_catalog_match_treats_failed_profile_lookup_as_empty(monkeypatch):
    import providers

    def broken_profile(_provider):
        raise OSError("profile lookup unavailable")

    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: [])
    monkeypatch.setattr(providers, "get_provider_profile", broken_profile)

    assert models_detect.current_provider_catalog_match("X", _PROVIDER) is None
