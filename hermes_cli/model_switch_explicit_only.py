"""Enforce explicit-only provider selection after /model routing settles.

The list holds built-in and plugin provider ids. Custom endpoints (bare ``custom``, ``custom:*``
and named ``providers:`` / ``custom_providers:`` entries) have no stable identity at this point,
so they cannot be listed and are never picked as the alternative route.
"""

from contextlib import suppress

from hermes_cli import config, model_switch, models_detect
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.runtime_provider_custom import named_custom_provider_config_path, persisted_provider_id

_KEY = "model_catalog.explicit_only_providers"


def _enforce_explicit_only(st: model_switch._Switch, caller_provider: str) -> model_switch.ModelSwitchResult | None:
    if caller_provider:
        return None  # The caller named the provider: nothing here applies.
    try:
        cfg = config.load_config_readonly()
    except (Exception, ConfigBackendUnavailable):
        cfg = None
    if type(cfg) is not dict:  # Unreadable, or a fallback copy: an unknown policy is not an absent one.
        return st.fail(f"Could not read the config to check {_KEY}. Fix the config or re-run with "
                       f"/model {st.raw_input.strip()} --provider <id>.")
    catalog = cfg.get("model_catalog")
    only = catalog.get("explicit_only_providers") if isinstance(catalog, dict) else None
    if only is None or only == []:
        return None
    if isinstance(only, str):
        only = [only]  # A hand-written scalar is one provider, not a disabled guard.
    if not isinstance(only, list) or any(not isinstance(name, str) or not name.strip() for name in only):
        return st.fail(f"{_KEY} must be a YAML list of non-empty provider IDs.")

    route_cfg = dict(cfg)
    if st.user_providers is not None:
        route_cfg["providers"] = st.user_providers
    if st.custom_providers is not None:
        route_cfg["custom_providers"] = st.custom_providers

    def plain(name: str) -> str:
        """Canonical id of a built-in or plugin provider; "" for any custom endpoint."""
        provider = model_switch._provider_identity(name, st.user_providers, st.custom_providers).lower()
        typed = name.strip().lower()
        if "custom" in (provider.split(":")[0], typed.split(":")[0]):
            return ""
        return "" if named_custom_provider_config_path(provider, route_cfg) else provider

    try:
        restricted = {plain(name) for name in only}
    except (Exception, ConfigBackendUnavailable):
        restricted = {""}
    if "" in restricted:
        return st.fail(f"{_KEY} accepts built-in and plugin provider IDs only, not custom endpoints.")

    target, model = st.target_provider, st.raw_input.strip()
    try:
        target = plain(target)
        if target not in restricted:
            return None  # Unlisted, or a custom endpoint (never listable).
        default = cfg.get("model")
        tried = set(restricted)
        for candidate in (st.current_provider, default.get("provider") if isinstance(default, dict) else None):
            key = plain(candidate) if candidate else ""
            if not key or key in tried:
                continue
            tried.add(key)
            alias = model_switch.resolve_alias(st.raw_input, candidate, st.user_providers, st.custom_providers)
            if alias and alias[0].strip().lower() == candidate.strip().lower():
                _, served, resolved_alias = alias
            else:
                served, resolved_alias = models_detect.current_provider_catalog_match(model, candidate), ""
            route = persisted_provider_id(candidate, st.user_providers)
            if served is not None and plain(route) == key:
                st.target_provider, st.new_model, st.resolved_alias = route, served, resolved_alias
                st.explicit_provider = ""  # A promoted config route must not supply the new route's credentials.
                return None
    except model_switch.AmbiguousAliasError as err:
        return st.fail(model_switch._ambiguous_alias_message(err))
    except (Exception, ConfigBackendUnavailable):
        pass  # An unverified alternative does not authorize the original route.
    target = target or st.target_provider
    label = st.provider_label or target
    with suppress(Exception, ConfigBackendUnavailable):
        label = st.provider_label or model_switch._switch_provider_label(st)
    return st.fail(
        f"'{model}' would use {label}, marked explicit-only in {_KEY}. "
        f"Re-run with /model {model} --provider {target}")
