"""Typed /model requests cannot implicitly select a provider marked explicit-only."""

import pytest

import providers
from hermes_cli import config, model_switch, models, models_detect, runtime_provider
from hermes_cli import models_validate
from hermes_cli import providers as provider_defs
from hermes_cli.config import load_config_readonly
from providers.base import ProviderProfile

_SUBSCRIPTION = "acme-sub"
_METERED = "anthropic"
_MODEL = "claude-fable-5-2"
_VARIANT = f"{_MODEL}[1m]"
_PROFILE = ProviderProfile(
    name=_SUBSCRIPTION, auth_type="external_process", base_url=f"process://{_SUBSCRIPTION}",
    fallback_models=(_VARIANT, "claude-opus-5-5[1m]", "claude-opus-5[1m]"),
)
_ROUTES = {
    _METERED: {"api_key": "metered-test-key", "base_url": "https://metered.example"},
    _SUBSCRIPTION: {"api_key": "subscription-test-key", "base_url": _PROFILE.base_url},
}


@pytest.fixture
def routing(monkeypatch):
    cfg = {"model_catalog": {"explicit_only_providers": [_METERED]}, "model": {"provider": _SUBSCRIPTION}}
    profiles = {_SUBSCRIPTION: _PROFILE}
    catalogs = {}
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    monkeypatch.setattr(config, "load_config_readonly", lambda: cfg)
    monkeypatch.setattr(providers, "get_provider_profile", profiles.get)
    monkeypatch.setattr(providers, "list_providers", list)
    monkeypatch.setattr(provider_defs, "_models_dev_info", lambda *a, **kw: None)
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: catalogs.get(provider, []))
    monkeypatch.setattr(models, "_find_openrouter_slug", lambda name: None)
    monkeypatch.setattr(models_detect, "provider_has_credentials", lambda provider: provider in _ROUTES)
    monkeypatch.setattr(model_switch, "get_model_info", lambda *a, **kw: None)
    monkeypatch.setattr(model_switch, "get_model_capabilities", lambda *a, **kw: None)
    monkeypatch.setattr(model_switch, "list_provider_models", lambda provider: [])
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda *, requested, **kw: _ROUTES[requested])
    monkeypatch.setattr(models_validate, "validate_requested_model", lambda *a, **kw: {"accepted": True})
    return cfg, profiles, catalogs


def _switch(model, current, **kwargs):
    route = _ROUTES[current]
    return model_switch.switch_model(
        model, current, "previous-model", current_base_url=route["base_url"],
        current_api_key=route["api_key"], **kwargs,
    )


def _assert_refused(result, model):
    assert not result.success
    assert result.target_provider != _METERED
    assert f"'{model}'" in result.error_message
    assert provider_defs.get_label(_METERED) in result.error_message
    assert "model_catalog.explicit_only_providers" in result.error_message
    assert f"/model {model} --provider {_METERED}" in result.error_message


def test_static_detection_refused_when_plugin_profile_is_missing(routing):
    _, profiles, _ = routing
    profiles.clear()

    _assert_refused(_switch(_MODEL, _SUBSCRIPTION), _MODEL)


def test_declared_plugin_variant_keeps_subscription(routing):
    result = _switch(_MODEL, _SUBSCRIPTION)

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model) == (_SUBSCRIPTION, _VARIANT)


def test_kept_explicit_only_provider_reroutes_to_configured_subscription(routing):
    result = _switch(_VARIANT, _METERED)

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model, result.resolved_via_alias) == (_SUBSCRIPTION, _VARIANT, _VARIANT)
    assert (result.api_key, result.base_url) == (_ROUTES[_SUBSCRIPTION]["api_key"], _PROFILE.base_url)


def test_kept_explicit_only_provider_refused_if_default_does_not_serve_model(routing):
    model = "claude-fable-5-2[200k]"

    _assert_refused(_switch(model, _METERED), model)


@pytest.mark.parametrize("flag,target,model", [
    (_METERED, _METERED, _MODEL), ("CLAUDE", _METERED, _MODEL), (_SUBSCRIPTION, _SUBSCRIPTION, _VARIANT),
])
def test_caller_can_explicitly_pick_provider(routing, flag, target, model):
    cfg, _, _ = routing
    cfg["model_catalog"]["explicit_only_providers"] = [_METERED.upper(), _SUBSCRIPTION]
    result = _switch(_MODEL, _SUBSCRIPTION, explicit_provider=flag)

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model) == (target, model)


@pytest.mark.parametrize("current,model", [(_SUBSCRIPTION, _MODEL), (_METERED, _VARIANT)])
@pytest.mark.parametrize("omit_key", [False, True], ids=["empty-list", "absent"])
def test_switch_parity_without_explicit_only_providers(routing, current, model, omit_key):
    cfg, profiles, _ = routing
    profiles.clear()
    cfg["model_catalog"]["explicit_only_providers"] = []
    if omit_key:
        cfg["model_catalog"].clear()
    result = _switch(model, current)

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model) == (_METERED, model)


def test_configured_route_cannot_promote_itself_to_explicit(routing):
    cfg, profiles, catalogs = routing
    profiles.clear()
    cfg["model_catalog"]["explicit_only_providers"] = [_METERED.upper()]
    catalogs[_SUBSCRIPTION] = [f"vendor/{_VARIANT}"]
    result = _switch(_MODEL, _SUBSCRIPTION, user_providers={_METERED: {"models": [_MODEL]}})

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model) == (_SUBSCRIPTION, f"vendor/{_VARIANT}")
    assert not result.resolved_via_alias
    assert (result.api_key, result.base_url) == (_ROUTES[_SUBSCRIPTION]["api_key"], _PROFILE.base_url)


def test_foreign_alias_cannot_override_current_catalog_match(routing):
    cfg, _, catalogs = routing
    alias = "preferred-model"
    cfg["model_aliases"] = {
        alias: {"provider": _METERED, "model": _MODEL, "base_url": _ROUTES[_METERED]["base_url"]},
    }
    cfg["model"]["provider"] = "acme-alt"
    catalogs["acme-alt"] = [alias]
    catalogs[_SUBSCRIPTION] = [f"vendor/{alias}"]
    result = _switch(alias, _SUBSCRIPTION)

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model) == (_SUBSCRIPTION, f"vendor/{alias}")
    assert not result.resolved_via_alias
    assert (result.api_key, result.base_url) == (_ROUTES[_SUBSCRIPTION]["api_key"], _PROFILE.base_url)


def test_alias_fallback_does_not_select_explicit_only_provider(routing, monkeypatch):
    _, profiles, _ = routing
    profiles.clear()
    monkeypatch.setattr(model_switch, "get_authenticated_provider_slugs", lambda **kw: [_METERED])
    monkeypatch.setattr(models, "static_catalog", lambda pid: [_MODEL] if pid == _METERED else [])

    _assert_refused(_switch("claude", _SUBSCRIPTION), "claude")


def test_ambiguous_candidate_reports_existing_disambiguation(routing, monkeypatch):
    monkeypatch.setattr(models, "static_catalog", lambda pid: [_MODEL] if pid == _METERED else [])

    result = _switch("claude", _METERED)

    assert not result.success
    assert "matches 3 models on acme-sub" in result.error_message
    assert "Pick one with /model <exact-model-name>." in result.error_message


def test_exception_checking_candidate_refuses_the_switch(routing, monkeypatch):
    _, profiles, _ = routing
    profiles.clear()

    def broken_match(model, provider):
        if provider == _SUBSCRIPTION:
            raise RuntimeError("catalog check failed")

    monkeypatch.setattr(models_detect, "current_provider_catalog_match", broken_match)
    _assert_refused(_switch(_VARIANT, _METERED), _VARIANT)


@pytest.mark.parametrize("fallback_copy", [False, True], ids=["raises", "fallback-copy"])
def test_unreadable_policy_refuses_a_switch_with_no_provider(routing, monkeypatch, fallback_copy):
    # An unreadable policy is not an absent one: only a caller-named provider may proceed.
    from hermes_cli.config_read_errors import FailedConfigRead

    cfg, _, _ = routing

    def unreadable_config():
        if fallback_copy:
            return FailedConfigRead({"model": cfg["model"]}, error=OSError("config unavailable"))
        raise OSError("config unavailable")

    monkeypatch.setattr(config, "load_config_readonly", unreadable_config)

    result = _switch(_VARIANT, _METERED)
    assert (result.success, result.base_url, result.api_key) == (False, "", "")
    assert "model_catalog.explicit_only_providers" in result.error_message
    assert "--provider" in result.error_message

    explicit = _switch(_MODEL, _SUBSCRIPTION, explicit_provider=_METERED)
    assert explicit.success, explicit.error_message
    assert explicit.target_provider == _METERED


@pytest.mark.parametrize("source", ["missing", "config", "alias"])
def test_bare_custom_is_never_promoted(routing, monkeypatch, source):
    # Bare ``custom`` can inherit the refused provider's URL and key, so the
    # guard skips it whatever endpoint it has; the switch is refused instead.
    cfg, _, _ = routing
    endpoint = "https://relay.example/v1"
    key = "relay-test-key"
    cfg["model"] = {"provider": "custom"}
    cfg["model_aliases"] = {
        "metered": {"provider": _METERED, "model": _MODEL},
        "relay": {"provider": "custom", "model": _MODEL},
    }
    if source == "config":
        cfg["model"].update(base_url=endpoint, api_key=key)
    if source == "alias":
        cfg["model_aliases"]["relay"].update(base_url=endpoint, api_key=key)
    monkeypatch.setattr(
        runtime_provider, "resolve_runtime_provider",
        lambda **kw: {"base_url": endpoint, "api_key": key})

    result = _switch(_MODEL, _METERED)

    assert (result.success, result.base_url, result.api_key) == (False, "", "")
    assert "explicit-only" in result.error_message


def _write_policy(monkeypatch, value):
    config.get_config_path().write_text(
        f"model_catalog:\n  explicit_only_providers: {value}\n", encoding="utf-8",
    )
    monkeypatch.setattr(config, "load_config_readonly", load_config_readonly)


@pytest.mark.parametrize("value", ["42", "[anthropic, 42]"])
def test_malformed_explicit_only_policy_refuses_implicit_switch(routing, monkeypatch, value):
    _, profiles, _ = routing
    profiles.clear()
    _write_policy(monkeypatch, value)

    result = _switch(_MODEL, _SUBSCRIPTION)
    assert (result.success, result.base_url, result.api_key) == (False, "", "")
    assert "model_catalog.explicit_only_providers" in result.error_message
    assert "list" in result.error_message

    explicit = _switch(_MODEL, _SUBSCRIPTION, explicit_provider=_METERED)
    assert explicit.success, explicit.error_message
    assert explicit.target_provider == _METERED


def test_scalar_policy_is_a_one_entry_list(routing, monkeypatch):
    # ``explicit_only_providers: anthropic`` behaves as ``[anthropic]``.
    _, profiles, _ = routing
    _write_policy(monkeypatch, _METERED)

    kept = _switch(_MODEL, _SUBSCRIPTION)
    assert kept.success, kept.error_message
    assert (kept.target_provider, kept.new_model) == (_SUBSCRIPTION, _VARIANT)

    profiles.clear()
    _assert_refused(_switch(_MODEL, _SUBSCRIPTION), _MODEL)


def test_null_policy_is_an_empty_list(routing, monkeypatch):
    _, profiles, _ = routing
    profiles.clear()
    _write_policy(monkeypatch, "null")

    result = _switch(_MODEL, _SUBSCRIPTION)
    assert result.success, result.error_message
    assert result.target_provider == _METERED  # stock routing, as with the key absent


def test_broken_unrelated_entry_does_not_block_an_explicit_pick(routing):
    cfg, _, _ = routing
    cfg["providers"] = {"broken": {"base_url": 42}}
    cfg["model_catalog"]["explicit_only_providers"] = [_METERED, "broken"]

    result = model_switch.switch_model(
        _MODEL, _SUBSCRIPTION, "previous-model", current_base_url=_PROFILE.base_url,
        current_api_key="subscription-test-key", explicit_provider=_METERED,
        user_providers=cfg["providers"])

    assert result.success, result.error_message
    assert result.target_provider == _METERED


_ENDPOINTS = [
    {"name": "free", "base_url": "https://free.example/v1", "model": "free-model"},
    {"name": "paid", "base_url": "https://paid.example/v1", "model": "paid-model"},
]


@pytest.mark.parametrize("entry", ["custom", "custom:paid", "paid", "relay"])
def test_custom_endpoint_cannot_be_listed(routing, entry):
    # Custom endpoints have no stable identity here, so listing one is a
    # config error that refuses every switch with no --provider instead of guarding half of them.
    cfg, _, _ = routing
    cfg["custom_providers"] = _ENDPOINTS
    cfg["providers"] = {"relay": {"base_url": "https://relay.example/v1", "api_key": "relay-test-key"}}
    cfg["model_catalog"]["explicit_only_providers"] = [_METERED, entry]

    result = model_switch.switch_model(
        "unlisted-model", "custom", "paid-model", current_base_url=_ENDPOINTS[1]["base_url"],
        current_api_key="paid-test-key", custom_providers=_ENDPOINTS, user_providers=cfg["providers"],
    )

    assert (result.success, result.base_url, result.api_key) == (False, "", "")
    assert "not custom endpoints" in result.error_message

    explicit = _switch(_MODEL, _SUBSCRIPTION, explicit_provider=_METERED)
    assert explicit.success, explicit.error_message


def test_kept_custom_session_is_outside_the_policy(routing):
    cfg, _, _ = routing
    cfg["custom_providers"] = _ENDPOINTS

    result = model_switch.switch_model(
        "unlisted-model", "custom", "paid-model", current_base_url=_ENDPOINTS[1]["base_url"],
        current_api_key="paid-test-key", custom_providers=_ENDPOINTS,
    )

    assert result.success, result.error_message
    assert result.target_provider != _METERED


def test_bare_custom_default_cannot_promote_first_compatible_endpoint(routing, monkeypatch):
    cfg, _, _ = routing
    relay = {"name": "relay", "base_url": "https://relay.example/v1", "api_key": "relay-test-key"}
    cfg["custom_providers"] = [relay]
    cfg["model"] = {"provider": "custom"}
    cfg["model_catalog"]["explicit_only_providers"] = ["moa"]
    cfg["moa"] = {"presets": {"default": {"enabled": True}}}
    cfg["model_aliases"] = {"default": {"provider": "custom:relay", "model": "relay-model"}}
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **kw: relay)

    result = model_switch.switch_model("default", "moa", "previous-preset", custom_providers=[relay])

    assert not result.success
    assert "/model default --provider moa" in result.error_message


def test_restricted_codex_can_fall_back_to_direct_openai_default(routing, monkeypatch):
    cfg, _, catalogs = routing
    cfg["model"] = {"provider": "openai"}
    cfg["model_catalog"]["explicit_only_providers"] = ["openai-codex"]
    model = "gpt-5.4"
    catalogs.update({"openai": [model], "openai-codex": [model]})
    codex = {"base_url": "https://chatgpt.com/backend-api/codex", "api_key": "codex-test-token"}
    direct = {"base_url": "https://api.openai.com/v1", "api_key": "openai-test-key"}
    routes = {"openai-codex": codex, "openai": direct}
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda *, requested, **kw: routes[requested])

    result = model_switch.switch_model(
        model, "openai-codex", "previous-model", current_base_url=codex["base_url"],
        current_api_key=codex["api_key"],
    )

    assert result.success, result.error_message
    assert (result.target_provider, result.new_model) == ("openai", model)
    assert (result.base_url, result.api_key) == (direct["base_url"], direct["api_key"])


def test_unavailable_subscription_catalog_is_probed_once_for_current_and_default(routing, monkeypatch):
    cfg, _, _ = routing
    cfg["model_catalog"]["explicit_only_providers"] = ["moa"]
    cfg["moa"] = {"presets": {"default": {"enabled": True}}}
    probes = []

    def empty_catalog(provider):
        probes.append(provider)
        return []

    monkeypatch.setattr(models, "cached_provider_model_ids", empty_catalog)

    result = _switch("default", _SUBSCRIPTION)

    assert not result.success
    assert "/model default --provider moa" in result.error_message
    assert probes == [_SUBSCRIPTION]
