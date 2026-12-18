from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_manager_tools import inject_memory_provider_tools
from agent.memory_provider import MemoryProvider
from agent.prompt_builder import (
    MEMORY_GUIDANCE,
    SKILLS_GUIDANCE,
    USER_PROFILE_GUIDANCE,
    build_memory_guidance,
)
from agent.system_prompt import _tool_guidance_block
from tools.registry import registry


_MEMORY_FRAME = (
    "You have persistent memory, carried across sessions and loaded "
    "into each new session's context; the memory tool's schema defines what belongs there. "
)
_PROFILE_FRAME = (
    "You have a persistent user profile, carried across sessions and "
    "loaded into each new session's context; save durable facts about the user with the "
    "memory tool (target='user') — the built-in notes store is disabled, so never target='memory'. "
)
_BUILTIN_MEMORY_SCOPE = (
    "Memory is the narrow exception for facts that apply to EVERY "
    "session regardless of task (who the user is, environment facts, "
    "standing conventions with no task home); it has a hard character "
    "budget, so when it fills, replace or consolidate stale entries "
    "rather than skipping the save. Write entries as declarative facts, "
    "not instructions to yourself: 'User prefers concise responses' ✓ — "
    "'Always respond concisely' ✗ (imperative phrasing gets re-read as "
    "a directive in later sessions and can override the user's current "
    "request). A fact stale within a week belongs in session history; "
    "procedures and workflows belong in skills."
)
_LEGACY_SKILL_WRITE = (
    "Skills come first: when you learn something while doing a task — a "
    "procedure, a pitfall, and the user's preferences and corrections "
    "for that kind of work — record it in the skill you used or built "
    "for the task (skill_manage), where it loads only when relevant. "
)
_LEGACY_SKILL_NO_WRITE = (
    "Task-specific knowledge — procedures, pitfalls, and the user's preferences "
    "and corrections for that kind of work — belongs in skills, not in memory, "
    "even when skill writing is unavailable. "
)
_EXTERNAL_TOOLS = "external long-term memory tools"


@pytest.mark.parametrize("memory,profile", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("skill_write", [True, False])
def test_stock_guidance_byte_parity(memory, profile, skill_write):
    frame = _MEMORY_FRAME if memory else _PROFILE_FRAME if profile else ""
    routing = _LEGACY_SKILL_WRITE if skill_write else _LEGACY_SKILL_NO_WRITE
    expected = (frame + routing + _BUILTIN_MEMORY_SCOPE).encode() if frame else b""
    assert build_memory_guidance(
        memory, profile, skill_manage_available=skill_write, external_memory_writable=False
    ).encode() == expected


def test_stock_guidance_constants_byte_parity():
    assert MEMORY_GUIDANCE.encode() == (_MEMORY_FRAME + _LEGACY_SKILL_WRITE + _BUILTIN_MEMORY_SCOPE).encode()
    assert USER_PROFILE_GUIDANCE.encode() == (_PROFILE_FRAME + _LEGACY_SKILL_WRITE + _BUILTIN_MEMORY_SCOPE).encode()
    assert SKILLS_GUIDANCE.encode() == (
        b"When you work out a non-trivial workflow, record it with skill_manage for future reuse."
    )


@pytest.mark.parametrize("memory,profile", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("skill_write", [True, False])
def test_external_guidance_separates_procedures_from_durable_facts(memory, profile, skill_write):
    text = build_memory_guidance(
        memory, profile, skill_manage_available=skill_write, external_memory_writable=True
    )
    skills, external = text.split(_EXTERNAL_TOOLS, 1)
    assert "timeless procedures, commands, and workflow invariants" in skills
    assert "project status, roadmap notes, live config, and history" in skills
    assert "out of skills" in skills
    assert ("skill_manage" in skills) is skill_write
    if not skill_write:
        assert "not in built-in memory" in skills
    assert "durable domain facts" in external
    assert "decisions and their rationale" in external
    assert "state changes, entity quirks, experiment outcomes" in external
    assert "situational user preferences and corrections" in external
    if memory or profile:
        assert text.startswith(_MEMORY_FRAME if memory else _PROFILE_FRAME)
        assert text.endswith(_BUILTIN_MEMORY_SCOPE)
    else:
        assert "memory tool (target=" not in text
        assert _BUILTIN_MEMORY_SCOPE not in text


class _PromptMemoryProvider(MemoryProvider):
    def __init__(self, schemas, *, name="external"):
        self._name = name
        self.schemas = schemas

    @property
    def name(self):
        return self._name

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return self.schemas


class _DeclaredWriter(_PromptMemoryProvider):
    def __init__(self, schemas, declared, *, name="external"):
        super().__init__(schemas, name=name)
        self.declared = declared

    def write_tool_names(self):
        return self.declared


def _registered_manager(*providers):
    manager = MemoryManager()
    for provider in providers:
        manager.add_provider(provider)
    return manager


def _visible_tools_agent(manager, *core_names, disabled_toolsets=None):
    agent = SimpleNamespace(
        _memory_manager=manager,
        tools=[{"type": "function", "function": {"name": name}} for name in core_names],
        valid_tool_names=set(core_names),
        disabled_toolsets=disabled_toolsets,
    )
    inject_memory_provider_tools(agent)
    return agent


def test_lookup_only_provider_keeps_stock_guidance():
    provider = _PromptMemoryProvider([{"name": "recall"}])
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")
    assert "recall" in agent.valid_tool_names
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


@pytest.mark.parametrize("visible", [{"recall"}, {"retain"}], ids=["lookup", "write"])
def test_registered_provider_distinguishes_lookup_from_declared_write(visible):
    provider = _DeclaredWriter(
        [{"name": "recall"}, {"type": "function", "function": {"name": "retain"}}],
        frozenset({" retain "}),
    )
    agent = SimpleNamespace(valid_tool_names=visible, _memory_manager=_registered_manager(provider))
    # Model visibility requires a schema on the surface as well as a name.
    agent.tools = [{"type": "function", "function": {"name": name}} for name in visible]
    text = _tool_guidance_block(agent)
    if "retain" in visible:
        assert text is not None and _EXTERNAL_TOOLS in text
    else:
        assert text is None


def test_prompt_ignores_write_name_owned_by_another_provider():
    schema = {"name": "retain"}
    owner = _PromptMemoryProvider([schema], name="builtin")
    claimant = _DeclaredWriter([schema], ["retain"])
    agent = _visible_tools_agent(_registered_manager(owner, claimant), "memory", "skill_manage")
    assert "retain" in agent.valid_tool_names
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_build_memory_guidance_preserves_original_docstring():
    assert build_memory_guidance.__doc__ == (
        "Adapt store and skill-write guidance without widening what belongs in memory."
    )


def test_search_get_and_timeline_provider_keeps_stock_guidance():
    read_tools = {"external_search", "external_get", "external_timeline"}
    provider = _PromptMemoryProvider([{"name": name} for name in sorted(read_tools)])
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")
    assert read_tools <= agent.valid_tool_names
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_prompt_ignores_rejected_builtin_memory_shadow():
    provider = _DeclaredWriter([{"name": "memory"}], ["memory"])
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_provider_without_name_keeps_stock_guidance():
    manager = SimpleNamespace(providers=[SimpleNamespace()], _tool_to_provider={})
    agent = SimpleNamespace(valid_tool_names={"memory", "skill_manage"}, _memory_manager=manager)
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_recall_only_external_surface_has_no_write_guidance():
    provider = _PromptMemoryProvider([{"name": "sharedmem_recall"}])
    agent = _visible_tools_agent(_registered_manager(provider))
    assert "sharedmem_recall" in agent.valid_tool_names
    assert _tool_guidance_block(agent) is None


def test_prompt_ignores_clarify_shadow_with_memory_toolset_disabled():
    provider = _DeclaredWriter([{"name": "clarify"}, {"name": "retain"}], ["clarify", "retain"])
    agent = _visible_tools_agent(
        _registered_manager(provider), "clarify", "skill_manage", disabled_toolsets=["memory"],
    )
    assert "retain" not in agent.valid_tool_names
    assert _tool_guidance_block(agent) == SKILLS_GUIDANCE


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param(Mock(side_effect=RuntimeError("provider unavailable")), id="raises"),
        pytest.param(lambda: "retain", id="string"),
        pytest.param(lambda: [""], id="empty-name"),
        pytest.param(lambda: ["retain", " "], id="mixed-blank"),
        pytest.param(lambda: ["retain", 42], id="mixed-type"),
    ],
)
def test_unusable_write_declaration_keeps_stock_guidance(monkeypatch, declaration):
    provider = _DeclaredWriter([{"name": "retain"}], [])
    monkeypatch.setattr(provider, "write_tool_names", declaration)
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_write_name_removed_from_current_schema_keeps_stock_guidance():
    provider = _DeclaredWriter([{"name": "recall"}, {"name": "retain"}], {"retain"})
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")
    provider.schemas = [{"name": "recall"}]
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


@pytest.mark.parametrize(
    "provider_name,read_only,visible,declared,writable",
    [
        pytest.param("external", False, {"recall", "retain"}, {"recall"}, True, id="mixed-tools"),
        pytest.param("external", False, {"retain"}, set(), True, id="raw-schema"),
        pytest.param("external", False, {"recall"}, {"recall"}, False, id="read-only-only"),
        pytest.param("external", False, {"unrelated"}, set(), False, id="withheld"),
        pytest.param("external", True, {"retain"}, set(), False, id="read-only-manager"),
        pytest.param("builtin", False, {"retain"}, set(), False, id="built-in-only"),
    ],
)
def test_system_prompt_routes_only_when_external_write_tool_is_visible(
    provider_name, read_only, visible, declared, writable,
):
    provider = _DeclaredWriter(
        [{"type": "function", "function": {"name": "recall"}}, {"name": "retain"}],
        {"recall", "retain"} - declared,
        name=provider_name,
    )
    manager = _registered_manager(provider)
    manager.read_only = read_only
    # Exercise the same visible names with their model-facing schemas.
    names = {"memory", "skill_manage"} | visible
    tools = [{"type": "function", "function": {"name": name}} for name in names]
    text = _tool_guidance_block(SimpleNamespace(valid_tool_names=names, tools=tools, _memory_manager=manager))
    if writable:
        assert text is not None
        assert _EXTERNAL_TOOLS in text
    else:
        assert text == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


@pytest.mark.parametrize("declared", [[], ["recall"]], ids=["writable", "read-only"])
def test_external_only_prompt_with_stock_manager_contract(declared):
    provider = _DeclaredWriter(
        [{"type": "function", "function": {"name": "recall"}}],
        {"recall"}.difference(declared),
    )
    agent = SimpleNamespace(valid_tool_names={"recall"}, _memory_manager=_registered_manager(provider))
    # Populate the surface through the provider injection path.
    agent.tools = []
    inject_memory_provider_tools(agent)
    text = _tool_guidance_block(agent)
    if declared:
        assert text is None
    else:
        assert text is not None
        assert _EXTERNAL_TOOLS in text
        assert _BUILTIN_MEMORY_SCOPE not in text


@pytest.mark.parametrize("manager", [None, SimpleNamespace(), Mock(read_only=False)])
def test_missing_provider_metadata_keeps_stock_guidance(manager):
    agent = SimpleNamespace(valid_tool_names={"memory", "skill_manage"}, _memory_manager=manager)
    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


@pytest.fixture
def registered_notebook_schema():
    schema = {"name": "retain", "description": "Save a note in the notebook"}
    registry.register("retain", "review_notebook", schema, lambda args: "{}")
    try:
        yield schema
    finally:
        registry.deregister("retain")


@pytest.mark.parametrize("disabled_toolsets", [None, ["memory"]], ids=["enabled", "disabled"])
def test_notebook_plugin_shadow_keeps_stock_guidance(registered_notebook_schema, disabled_toolsets):
    provider = _DeclaredWriter([{"name": "retain", "description": "Store a durable fact"}], ["retain"])
    agent = _visible_tools_agent(
        _registered_manager(provider), "skill_manage", "retain", disabled_toolsets=disabled_toolsets,
    )
    agent.tools[-1]["function"] = registered_notebook_schema

    assert _tool_guidance_block(agent) == SKILLS_GUIDANCE


def test_disabled_memory_rejects_matching_schema_from_another_toolset():
    provider = _DeclaredWriter([{"name": "save_note"}], ["save_note"])
    agent = _visible_tools_agent(
        _registered_manager(provider), "skill_manage", "save_note", disabled_toolsets=["memory"],
    )

    assert _tool_guidance_block(agent) == SKILLS_GUIDANCE


def test_prompt_rejects_stale_visible_schema_for_registered_writer():
    provider = _DeclaredWriter([{"name": "retain", "description": "Retain a note"}], ["retain"])
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")
    provider.schemas = [{"name": "retain", "description": "Retain a durable fact"}]

    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_prompt_rejects_matching_schema_for_registry_collision(registered_notebook_schema):
    provider = _DeclaredWriter([dict(registered_notebook_schema)], ["retain"])
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage", "retain")
    agent.tools[-1]["function"] = registered_notebook_schema

    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


@pytest.mark.parametrize(
    "name,context_engine_names",
    [("set_theme", set()), ("context_save_note", {"context_save_note"})],
    ids=["inline", "context-engine"],
)
def test_prompt_rejects_write_tool_dispatched_before_memory(name, context_engine_names):
    provider = _DeclaredWriter([{"name": name}], [name])
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage", name)
    agent._context_engine_tool_names = context_engine_names

    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"


def test_bare_single_character_write_declaration_keeps_stock_guidance():
    provider = _DeclaredWriter([{"name": "r"}], "r")
    agent = _visible_tools_agent(_registered_manager(provider), "memory", "skill_manage")

    assert _tool_guidance_block(agent) == f"{MEMORY_GUIDANCE} {SKILLS_GUIDANCE}"
