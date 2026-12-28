"""Load, validate, and resolve model profiles from `bot_profiles.toml`.

Called by `run_bot.py` before importing `forecasting_tools` so bad profile
files or missing API keys fail fast with exit code 2. Depends only on the
Python standard library and `bot_runtime.settings`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.limits import TOOL_NAMES, AgentLimits
from bot_runtime.settings import LINK_BUDGET_S, RESEARCHER, ModelLink, is_free_model

_SLUG_RE = re.compile(r"[a-z0-9-]+")
_ALLOWED_ACCESS = frozenset({"free", "free_tier", "paid"})
_ALLOWED_FUNDING = frozenset({"personal", "metaculus_credits"})
_ALLOWED_ENGINES = frozenset({"template", "agent"})
_ALLOWED_METHODS = frozenset({"playbook", "by_class"})
_ALLOWED_LOW_CONFIDENCE = frozenset({"publish", "withhold"})
_MAX_PRIOR_LINK_BUDGET_S = 600.0
_MAX_MEMBERS = 10
_MAX_TEMPERATURE = 2.0

_TOP_KEYS = frozenset({"schema_version", "default_profile", "spending", "models", "profiles"})
_SPENDING_KEYS = frozenset(
    {"max_usd_per_question", "max_usd_per_run", "max_usd_per_day", "max_key_limit_usd"}
)
_ALLOWED_EFFORT = ("low", "medium", "high", "xhigh", "max")
_PAID_KEY = "OPENROUTER_PERSONAL_API_KEY"
_MODEL_KEYS = frozenset(
    {
        "model",
        "access",
        "funding",
        "approved",
        "limit_group",
        "timeout_s",
        "attempts",
        "min_interval_s",
        "tokens_per_minute",
        "retry_in_rounds",
        "send_temperature",
        "max_output_tokens",
        "max_input_usd_per_m",
        "max_output_usd_per_m",
        "reasoning_effort",
    }
)
_TEMPLATE_PROFILE_KEYS = frozenset(
    {
        "description",
        "engine",
        "forecast",
        "parser",
        "researcher",
        "members",
        "forecast_temperature",
        "parser_temperature",
    }
)
_AGENT_PROFILE_KEYS = frozenset(
    {
        "description",
        "engine",
        "forecast",
        "researcher",
        "members",
        "forecast_temperature",
        "tools",
        "max_steps",
        "max_searches",
        "max_pages",
        "max_result_chars",
        "max_context_chars",
        "method",
        "second_opinion",
        "early_answer",
        "low_confidence",
    }
)
_AGENT_LIMIT_BOUNDS: dict[str, tuple[int, int]] = {
    "max_steps": (3, 40),
    "max_searches": (0, 20),
    "max_pages": (0, 30),
    "max_result_chars": (1000, 50000),
    "max_context_chars": (30000, 400000),
}
_TOOL_ENV_KEYS: dict[str, str] = {
    "fred": "FRED_API_KEY",
    "web_search": "TAVILY_API_KEY",
}


class ProfileError(ValueError):
    """Raised when `bot_profiles.toml` is missing, unreadable, or fails validation.

    Stores every validation problem found in `self.problems` so the caller can
    display all issues at once instead of stopping on the first error.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Profile:
    """One resolved forecasting strategy from `bot_profiles.toml`.

    The profile's `name` becomes the forecast log's `variant`. For template
    profiles (`engine="template"`), `parser` is also wired into the disabled
    `summarizer` role. For agent profiles (`engine="agent"`), `parser` is empty
    and `tools` plus `limits` define the agent's capabilities.
    """

    name: str
    description: str
    forecast: tuple[ModelLink, ...]
    parser: tuple[ModelLink, ...]
    researcher: str
    members: int
    forecast_temperature: float
    parser_temperature: float
    engine: str = "template"
    tools: tuple[str, ...] = ()
    limits: AgentLimits | None = None
    method: str = "playbook"
    second_opinion: ModelLink | None = None
    early_answer: bool = False
    low_confidence: str = "publish"


@dataclass(frozen=True)
class ProfileBook:
    """Validated collection of all profiles, spending caps, and file hash."""

    default_profile: str
    profiles: dict[str, Profile]
    unapproved: dict[str, list[str]]
    max_usd_per_run: float
    max_usd_per_day: float
    sha256: str
    max_usd_per_question: float = 0.0
    max_key_limit_usd: float = 0.0


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_unknown_keys(
    table: Mapping[str, Any],
    allowed: frozenset[str],
    context: str,
    problems: list[str],
) -> None:
    for key in sorted(table.keys()):
        if key not in allowed:
            problems.append(f"{context}: unknown key {key!r}")


def _validate_model_entry(
    key: str,
    raw: Any,
    problems: list[str],
) -> tuple[ModelLink | None, bool]:
    """Validate one `[models.<key>]` table and append any errors to `problems`.

    Checks provider prefixes, access-specific rules (free, free_tier, paid),
    required fields, and numeric bounds. Returns `(ModelLink, approved)` when
    valid, or `(None, approved)` if any field failed validation.
    """
    ctx = f"models.{key}"
    if not isinstance(raw, dict):
        problems.append(f"{ctx}: must be a table")
        return None, False

    _check_unknown_keys(raw, _MODEL_KEYS, ctx, problems)
    before = len(problems)

    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        problems.append(f"{ctx}.model: must be a non-empty string")
        model = ""
    elif not model.startswith(("gemini/", "openrouter/")):
        problems.append(f"{ctx}.model: must start with 'gemini/' or 'openrouter/', got {model!r}")

    access = raw.get("access")
    if not isinstance(access, str) or access not in _ALLOWED_ACCESS:
        problems.append(f"{ctx}.access: must be one of {sorted(_ALLOWED_ACCESS)}, got {access!r}")
        access = ""

    approved = raw.get("approved")
    if not isinstance(approved, bool):
        problems.append(f"{ctx}.approved: must be a boolean")
        approved = False

    limit_group = raw.get("limit_group")
    if not isinstance(limit_group, str) or not limit_group.strip():
        problems.append(f"{ctx}.limit_group: must be a non-empty string")
        limit_group = ""

    timeout_s = raw.get("timeout_s")
    if not _is_finite_number(timeout_s) or float(timeout_s) <= 0.0:
        problems.append(f"{ctx}.timeout_s: must be a finite number > 0")

    attempts = raw.get("attempts")
    if not _is_strict_int(attempts) or attempts < 1:
        problems.append(f"{ctx}.attempts: must be an integer >= 1")

    min_interval_s = raw.get("min_interval_s")
    if not _is_finite_number(min_interval_s) or float(min_interval_s) < 0.0:
        problems.append(f"{ctx}.min_interval_s: must be a finite number >= 0")

    tokens_per_minute: int | None = None
    if "tokens_per_minute" in raw:
        tpm = raw["tokens_per_minute"]
        if not _is_strict_int(tpm) or tpm < 1:
            problems.append(f"{ctx}.tokens_per_minute: must be an integer >= 1")
        else:
            tokens_per_minute = tpm

    retry_in_rounds = raw.get("retry_in_rounds")
    if not isinstance(retry_in_rounds, bool):
        problems.append(f"{ctx}.retry_in_rounds: must be a boolean")

    send_temperature = raw.get("send_temperature", True)
    if not isinstance(send_temperature, bool):
        problems.append(f"{ctx}.send_temperature: must be a boolean")

    max_output_tokens: int | None = None
    if "max_output_tokens" in raw:
        mot = raw["max_output_tokens"]
        if not _is_strict_int(mot) or mot < 1:
            problems.append(f"{ctx}.max_output_tokens: must be an integer >= 1")
        else:
            max_output_tokens = mot

    reasoning_effort: str | None = None
    if "reasoning_effort" in raw:
        effort = raw["reasoning_effort"]
        if not isinstance(effort, str) or effort not in _ALLOWED_EFFORT:
            problems.append(
                f"{ctx}.reasoning_effort: must be one of {list(_ALLOWED_EFFORT)}, got {effort!r}"
            )
        elif model and not model.startswith("openrouter/"):
            problems.append(f"{ctx}.reasoning_effort: only for 'openrouter/' models")
        else:
            reasoning_effort = effort

    funding: str | None = None
    max_in = 0.0
    max_out = 0.0

    if access == "free":
        if model and not is_free_model(model):
            problems.append(f"{ctx}: access='free' requires a free model name, got {model!r}")
        for forbidden in ("funding", "max_input_usd_per_m", "max_output_usd_per_m"):
            if forbidden in raw:
                problems.append(f"{ctx}.{forbidden}: not allowed when access is 'free'")
    elif access == "free_tier":
        if model and not model.startswith("gemini/"):
            problems.append(f"{ctx}: access='free_tier' requires a 'gemini/' model, got {model!r}")
        for forbidden in ("funding", "max_input_usd_per_m", "max_output_usd_per_m"):
            if forbidden in raw:
                problems.append(f"{ctx}.{forbidden}: not allowed when access is 'free_tier'")
    elif access == "paid":
        if model and (not model.startswith("openrouter/") or model.endswith(":free")):
            problems.append(
                f"{ctx}: access='paid' requires a non-':free' 'openrouter/' model, got {model!r}"
            )
        raw_funding = raw.get("funding")
        if not isinstance(raw_funding, str) or raw_funding not in _ALLOWED_FUNDING:
            problems.append(
                f"{ctx}.funding: must be one of {sorted(_ALLOWED_FUNDING)}, got {raw_funding!r}"
            )
        else:
            funding = raw_funding
        if max_output_tokens is None and "max_output_tokens" not in raw:
            problems.append(f"{ctx}.max_output_tokens: required for paid models (integer >= 1)")
        raw_in = raw.get("max_input_usd_per_m")
        if not _is_finite_number(raw_in) or float(raw_in) <= 0.0:
            problems.append(f"{ctx}.max_input_usd_per_m: must be a finite number > 0")
        else:
            max_in = float(raw_in)
        raw_out = raw.get("max_output_usd_per_m")
        if not _is_finite_number(raw_out) or float(raw_out) <= 0.0:
            problems.append(f"{ctx}.max_output_usd_per_m: must be a finite number > 0")
        else:
            max_out = float(raw_out)

    if len(problems) > before:
        return None, approved

    link = ModelLink(
        model=model,
        limit_group=limit_group,
        timeout_s=float(timeout_s),
        attempts=int(attempts),
        min_interval_s=float(min_interval_s),
        tokens_per_minute=tokens_per_minute,
        key=key,
        access=access,
        funding=funding,
        retry_in_rounds=bool(retry_in_rounds),
        send_temperature=bool(send_temperature),
        max_output_tokens=max_output_tokens,
        max_input_usd_per_m=max_in,
        max_output_usd_per_m=max_out,
        reasoning_effort=reasoning_effort,
    )
    return link, approved


def _validate_cross_model_rules(
    links: Mapping[str, ModelLink],
    problems: list[str],
) -> None:
    """Verify consistency rules that span multiple model entries.

    Appends to `problems` if the same model string declares conflicting
    `access` values, or if two entries share a `limit_group` with different
    `access`, `funding`, `min_interval_s`, or `tokens_per_minute`.
    """
    by_model: dict[str, tuple[str, str]] = {}
    by_group: dict[str, tuple[str, ModelLink]] = {}

    for key, link in links.items():
        prev_model = by_model.get(link.model)
        if prev_model is None:
            by_model[link.model] = (key, link.access)
        elif prev_model[1] != link.access:
            problems.append(
                f"models.{key}: model {link.model!r} has access {link.access!r}, "
                f"conflicting with models.{prev_model[0]} ({prev_model[1]!r})"
            )

        prev_group = by_group.get(link.limit_group)
        if prev_group is None:
            by_group[link.limit_group] = (key, link)
        else:
            other_key, other = prev_group
            mismatches: list[str] = []
            if link.access != other.access:
                mismatches.append(f"access ({link.access!r} vs {other.access!r})")
            if link.funding != other.funding:
                mismatches.append(f"funding ({link.funding!r} vs {other.funding!r})")
            if link.min_interval_s != other.min_interval_s:
                mismatches.append(
                    f"min_interval_s ({link.min_interval_s} vs {other.min_interval_s})"
                )
            if link.tokens_per_minute != other.tokens_per_minute:
                mismatches.append(
                    f"tokens_per_minute ({link.tokens_per_minute!r} vs {other.tokens_per_minute!r})"
                )
            if mismatches:
                problems.append(
                    f"models.{key} and models.{other_key} share limit_group "
                    f"{link.limit_group!r} with conflicting {', '.join(mismatches)}"
                )


def _validate_chain(
    raw_chain: Any,
    *,
    context: str,
    models: Mapping[str, ModelLink],
    all_model_keys: frozenset[str],
    problems: list[str],
) -> tuple[ModelLink, ...] | None:
    """Resolve and validate one profile chain (`forecast` or `parser`).

    Checks that every key exists, no model string appears twice in the same
    chain, and prior links leave enough time budget to reach the last link.
    Returns a tuple of `ModelLink`s when valid, or `None` after recording errors.
    """
    if not isinstance(raw_chain, list) or not raw_chain:
        problems.append(f"{context}: must be a non-empty list of model keys")
        return None

    resolved: list[ModelLink] = []
    seen_models: set[str] = set()
    chain_ok = True

    for item in raw_chain:
        if not isinstance(item, str) or not item:
            problems.append(f"{context}: model key must be a non-empty string, got {item!r}")
            chain_ok = False
            continue
        if item not in all_model_keys:
            problems.append(f"{context}: unknown model key {item!r}")
            chain_ok = False
            continue
        link = models.get(item)
        if link is None:
            # The model entry itself already reported its own validation problems.
            chain_ok = False
            continue
        if link.model in seen_models:
            problems.append(
                f"{context}: model {link.model!r} appears more than once in the same chain"
            )
            chain_ok = False
            continue
        seen_models.add(link.model)
        resolved.append(link)

    if not chain_ok:
        return None

    prior_budget = sum(min(LINK_BUDGET_S, lnk.attempts * lnk.timeout_s) for lnk in resolved[:-1])
    if prior_budget > _MAX_PRIOR_LINK_BUDGET_S:
        problems.append(
            f"{context}: last link may be unreachable "
            f"(prior links budget sum is {prior_budget:.1f}s > {_MAX_PRIOR_LINK_BUDGET_S:.0f}s)"
        )
        return None

    return tuple(resolved)


def _read_spending(spending: Mapping[str, Any], problems: list[str]) -> dict[str, float]:
    """Read the four caps of `[spending]`, reporting bad values and caps in the wrong order.

    The caps of a question and of the key may be missing and are then 0, which
    keeps paid models locked. The order is checked only when all four are above 0.
    """
    _check_unknown_keys(spending, _SPENDING_KEYS, "spending", problems)
    caps: dict[str, float] = {}
    order = ("max_usd_per_question", "max_usd_per_run", "max_usd_per_day", "max_key_limit_usd")
    for name in order:
        default = 0.0 if name in ("max_usd_per_question", "max_key_limit_usd") else None
        value = spending.get(name, default)
        if not _is_finite_number(value) or float(value) < 0.0:
            problems.append(f"spending.{name}: must be a finite number >= 0")
            caps[name] = 0.0
        else:
            caps[name] = float(value)
    if all(caps[name] > 0.0 for name in order):
        for smaller, larger in itertools.pairwise(order):
            if caps[smaller] > caps[larger]:
                problems.append(f"spending.{smaller}: must not be above {larger}")
    return caps


def load_profiles(path: Path) -> ProfileBook:
    """Read and validate the entire profiles TOML file, returning a `ProfileBook`.

    Collects every validation problem across top-level fields, spending caps,
    model definitions, cross-model group rules, and profile chains before
    raising `ProfileError`. Missing, unreadable, or malformed TOML files also
    raise `ProfileError`.
    """
    path = Path(path)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ProfileError([f"cannot read profiles file {path}: {exc}"]) from exc

    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ProfileError([f"invalid TOML in {path}: {exc}"]) from exc

    problems: list[str] = []
    _check_unknown_keys(data, _TOP_KEYS, "root", problems)

    schema_version = data.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != 1:
        problems.append(f"schema_version: must be 1, got {schema_version!r}")

    default_profile = data.get("default_profile")
    if not isinstance(default_profile, str) or not default_profile.strip():
        problems.append("default_profile: must be a non-empty string")
        default_profile = ""

    caps: dict[str, float] = {}
    spending = data.get("spending")
    if not isinstance(spending, dict):
        problems.append("spending: must be a table")
    else:
        caps = _read_spending(spending, problems)

    models_raw = data.get("models")
    links: dict[str, ModelLink] = {}
    approved_map: dict[str, bool] = {}
    all_model_keys: frozenset[str] = frozenset()
    if not isinstance(models_raw, dict) or not models_raw:
        problems.append("models: must be a non-empty table")
    else:
        all_model_keys = frozenset(models_raw.keys())
        for key, raw_model in models_raw.items():
            link, is_approved = _validate_model_entry(key, raw_model, problems)
            approved_map[key] = is_approved
            if link is not None:
                links[key] = link
        _validate_cross_model_rules(links, problems)

    profiles_raw = data.get("profiles")
    profiles: dict[str, Profile] = {}
    unapproved: dict[str, list[str]] = {}
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        problems.append("profiles: must be a non-empty table")
    else:
        for name, raw_prof in profiles_raw.items():
            ctx = f"profiles.{name}"
            if not _SLUG_RE.fullmatch(name):
                problems.append(f"{ctx}: profile name must match [a-z0-9-]+")
            if not isinstance(raw_prof, dict):
                problems.append(f"{ctx}: must be a table")
                continue

            engine = raw_prof.get("engine", "template")
            if not isinstance(engine, str) or engine not in _ALLOWED_ENGINES:
                problems.append(
                    f"{ctx}.engine: must be one of {sorted(_ALLOWED_ENGINES)}, got {engine!r}"
                )
                continue

            allowed_keys = _AGENT_PROFILE_KEYS if engine == "agent" else _TEMPLATE_PROFILE_KEYS
            _check_unknown_keys(raw_prof, allowed_keys, ctx, problems)
            before = len(problems)

            description = raw_prof.get("description")
            if not isinstance(description, str):
                problems.append(f"{ctx}.description: must be a string")
                description = ""

            researcher = raw_prof.get("researcher")
            if researcher != RESEARCHER:
                problems.append(f"{ctx}.researcher: must be {RESEARCHER!r}, got {researcher!r}")

            members = raw_prof.get("members")
            if not _is_strict_int(members) or not (1 <= members <= _MAX_MEMBERS):
                problems.append(f"{ctx}.members: must be an integer from 1 to {_MAX_MEMBERS}")

            f_temp = raw_prof.get("forecast_temperature")
            if not _is_finite_number(f_temp) or not (0.0 <= float(f_temp) <= _MAX_TEMPERATURE):
                problems.append(f"{ctx}.forecast_temperature: must be a finite number from 0 to 2")

            forecast_chain = _validate_chain(
                raw_prof.get("forecast"),
                context=f"{ctx}.forecast",
                models=links,
                all_model_keys=all_model_keys,
                problems=problems,
            )

            parser_chain: tuple[ModelLink, ...] | None = ()
            p_temp: Any = 0.0
            tools_tuple: tuple[str, ...] = ()
            limits_obj: AgentLimits | None = None
            method_name = "playbook"
            second_opinion_link: ModelLink | None = None
            early_answer_flag = False
            low_confidence_mode = "publish"

            if engine == "template":
                p_temp = raw_prof.get("parser_temperature")
                if not _is_finite_number(p_temp) or not (0.0 <= float(p_temp) <= _MAX_TEMPERATURE):
                    problems.append(
                        f"{ctx}.parser_temperature: must be a finite number from 0 to 2"
                    )
                parser_chain = _validate_chain(
                    raw_prof.get("parser"),
                    context=f"{ctx}.parser",
                    models=links,
                    all_model_keys=all_model_keys,
                    problems=problems,
                )
            else:
                raw_tools = raw_prof.get("tools")
                if not isinstance(raw_tools, list) or not raw_tools:
                    problems.append(f"{ctx}.tools: must be a non-empty list of tool names")
                else:
                    seen_tools: set[str] = set()
                    valid_tools: list[str] = []
                    for tname in raw_tools:
                        if not isinstance(tname, str) or tname not in TOOL_NAMES:
                            problems.append(
                                f"{ctx}.tools: unknown tool {tname!r} (allowed: {list(TOOL_NAMES)})"
                            )
                        elif tname in seen_tools:
                            problems.append(f"{ctx}.tools: duplicate tool {tname!r}")
                        else:
                            seen_tools.add(tname)
                            valid_tools.append(tname)
                    tools_tuple = tuple(valid_tools)

                limit_vals: dict[str, int] = {}
                for field_name, (lo, hi) in _AGENT_LIMIT_BOUNDS.items():
                    val = raw_prof.get(field_name)
                    if not _is_strict_int(val) or not (lo <= val <= hi):
                        problems.append(f"{ctx}.{field_name}: must be an integer from {lo} to {hi}")
                    else:
                        limit_vals[field_name] = int(val)
                if len(limit_vals) == len(_AGENT_LIMIT_BOUNDS):
                    limits_obj = AgentLimits(**limit_vals)

                raw_method = raw_prof.get("method", "playbook")
                if not isinstance(raw_method, str) or raw_method not in _ALLOWED_METHODS:
                    problems.append(
                        f"{ctx}.method: must be one of {sorted(_ALLOWED_METHODS)}, got {raw_method!r}"
                    )
                else:
                    method_name = raw_method

                raw_early = raw_prof.get("early_answer", False)
                if not isinstance(raw_early, bool):
                    problems.append(f"{ctx}.early_answer: must be a boolean")
                else:
                    early_answer_flag = raw_early

                raw_lc = raw_prof.get("low_confidence", "publish")
                if not isinstance(raw_lc, str) or raw_lc not in _ALLOWED_LOW_CONFIDENCE:
                    problems.append(
                        f"{ctx}.low_confidence: must be one of "
                        f"{sorted(_ALLOWED_LOW_CONFIDENCE)}, got {raw_lc!r}"
                    )
                else:
                    low_confidence_mode = raw_lc
                    if low_confidence_mode == "withhold":
                        if method_name != "by_class":
                            problems.append(
                                f"{ctx}.low_confidence: 'withhold' requires method = 'by_class'"
                            )
                        if _is_strict_int(members) and members != 1:
                            problems.append(
                                f"{ctx}.low_confidence: 'withhold' requires members = 1"
                            )
                        if early_answer_flag:
                            problems.append(
                                f"{ctx}.low_confidence: 'withhold' cannot be combined with "
                                "early_answer = true"
                            )

                if "second_opinion" in raw_prof:
                    raw_so = raw_prof["second_opinion"]
                    if not isinstance(raw_so, str) or not raw_so:
                        problems.append(
                            f"{ctx}.second_opinion: model key must be a non-empty string"
                        )
                    elif raw_so not in all_model_keys:
                        problems.append(f"{ctx}.second_opinion: unknown model key {raw_so!r}")
                    else:
                        so_link = links.get(raw_so)
                        if so_link is not None:
                            if forecast_chain is not None and any(
                                lnk.key == so_link.key or lnk.model == so_link.model
                                for lnk in forecast_chain
                            ):
                                problems.append(
                                    f"{ctx}.second_opinion: model {so_link.model!r} must not "
                                    "also appear in forecast"
                                )
                            elif "fred" in tools_tuple and so_link.model.endswith(":free"):
                                problems.append(
                                    f"{ctx}: 'fred' tool cannot be combined with ':free' models"
                                )
                            else:
                                second_opinion_link = so_link

                if forecast_chain is not None:
                    if "fred" in tools_tuple and any(
                        lnk.model.endswith(":free") for lnk in forecast_chain
                    ):
                        problems.append(
                            f"{ctx}: 'fred' tool cannot be combined with ':free' models"
                        )
                    if limits_obj is not None:
                        tpms = [
                            lnk.tokens_per_minute
                            for lnk in forecast_chain
                            if lnk.tokens_per_minute is not None
                        ]
                        if tpms and (limits_obj.max_context_chars / 3.0) > min(tpms):
                            problems.append(
                                f"{ctx}.max_context_chars: {limits_obj.max_context_chars}/3 "
                                f"exceeds smallest tokens_per_minute ({min(tpms)})"
                            )

            if len(problems) == before and forecast_chain is not None and parser_chain is not None:
                profile = Profile(
                    name=name,
                    description=description,
                    forecast=forecast_chain,
                    parser=parser_chain,
                    researcher=str(researcher),
                    members=int(members),
                    forecast_temperature=float(f_temp),
                    parser_temperature=float(p_temp),
                    engine=engine,
                    tools=tools_tuple,
                    limits=limits_obj,
                    method=method_name,
                    second_opinion=second_opinion_link,
                    early_answer=early_answer_flag,
                    low_confidence=low_confidence_mode,
                )
                profiles[name] = profile
                missing_approval: list[str] = []
                extra_links = (second_opinion_link,) if second_opinion_link is not None else ()
                for lnk in (*forecast_chain, *parser_chain, *extra_links):
                    if not approved_map.get(lnk.key, False) and lnk.key not in missing_approval:
                        missing_approval.append(lnk.key)
                unapproved[name] = missing_approval

        if default_profile and default_profile not in profiles_raw:
            problems.append(f"default_profile: {default_profile!r} does not exist in [profiles]")

    if problems:
        raise ProfileError(problems)

    return ProfileBook(
        default_profile=default_profile,
        profiles=profiles,
        unapproved=unapproved,
        max_usd_per_run=caps["max_usd_per_run"],
        max_usd_per_day=caps["max_usd_per_day"],
        sha256=file_sha,
        max_usd_per_question=caps["max_usd_per_question"],
        max_key_limit_usd=caps["max_key_limit_usd"],
    )


def _env_key_present(environ: Mapping[str, str], key_name: str) -> bool:
    val = environ.get(key_name, "").strip()
    return bool(val) and val != "REPLACE_ME"


def _profile_links(profile: Profile) -> tuple[ModelLink, ...]:
    """Return every model link that `profile` may call, second opinion included."""
    second = (profile.second_opinion,) if profile.second_opinion is not None else ()
    return (*profile.forecast, *profile.parser, *second)


def paid_key_name(profile: Profile) -> str | None:
    """Return the name of the key that pays for `profile`, or None when all its models are free."""
    if any(link.access == "paid" for link in _profile_links(profile)):
        return _PAID_KEY
    return None


def _paid_reasons(book: ProfileBook, profile: Profile, environ: Mapping[str, str]) -> list[str]:
    """Return why a profile with a paid model may not run, judged without any network request."""
    links = _profile_links(profile)
    reasons: list[str] = []
    if profile.engine != "agent" or profile.members != 1:
        reasons.append("paid models need the agent engine with members = 1")
    if any(link.access != "paid" for link in links):
        reasons.append("a paid profile may not contain a free model")
    if any(link.funding == "metaculus_credits" for link in links):
        reasons.append("donated credits are not supported yet")
    caps = {
        "max_usd_per_question": book.max_usd_per_question,
        "max_usd_per_run": book.max_usd_per_run,
        "max_usd_per_day": book.max_usd_per_day,
        "max_key_limit_usd": book.max_key_limit_usd,
    }
    locked = [name for name, value in caps.items() if value <= 0.0]
    if locked:
        reasons.append(
            f"paid models are locked: {', '.join(locked)} {'is' if len(locked) == 1 else 'are'} 0"
        )
    if not _env_key_present(environ, _PAID_KEY):
        reasons.append(f"missing provider key {_PAID_KEY}")
    elif environ[_PAID_KEY].strip() == environ.get("OPENROUTER_API_KEY", "").strip():
        reasons.append(f"{_PAID_KEY} must not be the same key as OPENROUTER_API_KEY")
    return reasons


def check_runnable(
    book: ProfileBook,
    name: str,
    environ: Mapping[str, str],
) -> list[str]:
    """Return human-readable reasons why profile `name` cannot run right now.

    Checks that the profile exists, all of its models are approved, paid
    models have caps, a key of their own and no free model beside them,
    required provider API keys are set, and any tool keys (`FRED_API_KEY`, `TAVILY_API_KEY`) are
    present and not `REPLACE_ME`. Never includes secret values in the output.
    Returns an empty list when the profile is ready to run.
    """
    profile = book.profiles.get(name)
    if profile is None:
        return [f"unknown profile {name!r}"]

    reasons: list[str] = []
    for key in book.unapproved.get(name, []):
        reasons.append(f"model {key!r} is not approved")

    all_links = _profile_links(profile)
    if paid_key_name(profile) is not None:
        reasons.extend(_paid_reasons(book, profile, environ))

    missing_keys: set[str] = set()
    for link in all_links:
        if link.access == "paid":
            continue
        if link.model.startswith("gemini/"):
            if (
                not _env_key_present(environ, "GEMINI_API_KEY")
                and "GEMINI_API_KEY" not in missing_keys
            ):
                missing_keys.add("GEMINI_API_KEY")
                reasons.append("missing provider key GEMINI_API_KEY")
        elif (
            link.model.startswith("openrouter/")
            and not _env_key_present(environ, "OPENROUTER_API_KEY")
            and "OPENROUTER_API_KEY" not in missing_keys
        ):
            missing_keys.add("OPENROUTER_API_KEY")
            reasons.append("missing provider key OPENROUTER_API_KEY")

    for tool_name in profile.tools:
        env_key = _TOOL_ENV_KEYS.get(tool_name)
        if env_key and not _env_key_present(environ, env_key) and env_key not in missing_keys:
            missing_keys.add(env_key)
            reasons.append(f"missing tool key {env_key}")

    return reasons


def _link_identity(link: ModelLink, temperature: float) -> dict[str, Any]:
    """Return what makes `link` a different strategy: model, temperature, output limit and thinking.

    The thinking effort appears only when it is set, so older identities keep their hash.
    """
    out: dict[str, Any] = {
        "model": link.model,
        "temperature": temperature if link.send_temperature else None,
        "max_output_tokens": link.max_output_tokens,
    }
    if link.reasoning_effort is not None:
        out["reasoning_effort"] = link.reasoning_effort
    return out


def strategy_identity(profile: Profile) -> dict[str, Any]:
    """Return the strategy-only fields of `profile` that define forecast identity.

    Template profiles keep the exact legacy schema (`forecast`, `parser`,
    `researcher`, `members`). Agent profiles record `engine`, `forecast`,
    `members`, sorted `tools`, and `limits`. Operational parameters such as
    timeouts and pacing are excluded so tuning them does not split history.
    """
    forecast_list = [
        _link_identity(link, profile.forecast_temperature) for link in profile.forecast
    ]
    if profile.engine == "agent":
        assert profile.limits is not None
        out: dict[str, Any] = {
            "engine": "agent",
            "forecast": forecast_list,
            "members": profile.members,
            "tools": sorted(profile.tools),
            "limits": {
                "max_steps": profile.limits.max_steps,
                "max_searches": profile.limits.max_searches,
                "max_pages": profile.limits.max_pages,
                "max_result_chars": profile.limits.max_result_chars,
                "max_context_chars": profile.limits.max_context_chars,
            },
        }
        if profile.method != "playbook":
            out["method"] = profile.method
        if profile.second_opinion is not None:
            out["second_opinion"] = _link_identity(
                profile.second_opinion, profile.forecast_temperature
            )
        if profile.early_answer:
            out["early_answer"] = True
        if profile.low_confidence != "publish":
            out["low_confidence"] = profile.low_confidence
        return out
    return {
        "forecast": forecast_list,
        "parser": [_link_identity(link, profile.parser_temperature) for link in profile.parser],
        "researcher": profile.researcher,
        "members": profile.members,
    }


def operation_settings(book: ProfileBook, profile: Profile) -> dict[str, Any]:
    """Return the operational settings of `profile` (everything outside strategy identity).

    Captures per-model timeouts, retries, pacing, limit groups, round flags,
    access/funding, price ceilings, and run/day spending caps so reports can
    detect when operational settings changed within one strategy group. The
    caps of a question and of the key appear only for profiles with a paid
    model, so the hash of every free profile stays as it was.
    """
    used_links: dict[str, ModelLink] = {}
    for link in _profile_links(profile):
        used_links.setdefault(link.key or link.model, link)

    out: dict[str, Any] = {
        "max_usd_per_run": book.max_usd_per_run,
        "max_usd_per_day": book.max_usd_per_day,
        "models": {
            key: {
                "access": link.access,
                "funding": link.funding,
                "limit_group": link.limit_group,
                "timeout_s": link.timeout_s,
                "attempts": link.attempts,
                "min_interval_s": link.min_interval_s,
                "tokens_per_minute": link.tokens_per_minute,
                "retry_in_rounds": link.retry_in_rounds,
                "max_input_usd_per_m": link.max_input_usd_per_m,
                "max_output_usd_per_m": link.max_output_usd_per_m,
            }
            for key, link in sorted(used_links.items())
        },
    }
    if paid_key_name(profile) is not None:
        out["max_usd_per_question"] = book.max_usd_per_question
        out["max_key_limit_usd"] = book.max_key_limit_usd
        for key, link in used_links.items():
            if link.reasoning_effort is not None:
                out["models"][key]["reasoning_effort"] = link.reasoning_effort
    return out


def short_hash(data: Mapping[str, Any]) -> str:
    """Return the first 12 hex digits of SHA-256 over canonical sorted JSON."""
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]


def differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Return `(field, val_a, val_b)` for each differing top-level field, sorted by name.

    Missing keys are treated as `None`.
    """
    out: list[tuple[str, Any, Any]] = []
    for field in sorted(set(a.keys()) | set(b.keys())):
        val_a = a.get(field)
        val_b = b.get(field)
        if val_a != val_b:
            out.append((field, val_a, val_b))
    return out


def required_members(members: int) -> int:
    """Return the minimum successful ensemble members (`ceil(0.5 * members)`).

    Matches the forecasting framework's 0.5 success threshold and determines
    when stalled members stop waiting for extra outage rounds.
    """
    return math.ceil(0.5 * members)


def run_metadata(book: ProfileBook, profile: Profile) -> dict[str, Any]:
    """Build the profile metadata dictionary stored in `run_started.data['profile']`."""
    identity = strategy_identity(profile)
    operation = operation_settings(book, profile)
    return {
        "name": profile.name,
        "file_sha256": book.sha256,
        "identity": identity,
        "operation": operation,
        "operation_hash": short_hash(operation),
    }
