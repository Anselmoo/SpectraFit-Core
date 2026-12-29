"""Every develop push pipeline runs the Python suite and gates the dev wheel on it.

``dev-wheel:publish`` uploads a development wheel on every push to ``develop``.
That wheel must never reach the registry without a JUnit report from a
``test:python:pytest`` run at its own commit, so ``test:python:pytest`` (and
``build:ext:dev``, the extension it tests) carry a develop rule next to
``.rules_full_only``, and ``dev-wheel:publish`` needs the pytest job. The need is
``optional: true`` because publish stays a manual dry run on lone feature-branch
pipelines, where pytest does not exist; these tests show that wherever publish
starts on its own, pytest is in the same pipeline.

The checks load ``.gitlab-ci.yml`` and ``.gitlab/*.yml``, resolve ``!reference``
and ``extends:``, and evaluate each job's ``rules:`` for a fixed set of pipeline
types with a small evaluator. The evaluator knows only the operators the
repository uses (a bare ``$VAR``, ``==`` and ``!=`` against a string or a
variable, ``=~`` against a ``/regex/``, ``&&`` binding tighter than ``||``) and
raises on anything else, so a new operator fails these tests instead of being
misread.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_RESERVED = {"stages", "workflow", "include", "default", "variables"}
_AUTOMATIC = {"on_success", "always", "delayed"}

PIPELINES: dict[str, dict[str, str]] = {
    "develop push": {"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "push"},
    "develop web": {"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "web"},
    "develop schedule": {"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "schedule"},
    "develop api": {"CI_COMMIT_BRANCH": "develop", "CI_PIPELINE_SOURCE": "api"},
    "main push": {"CI_COMMIT_BRANCH": "main", "CI_PIPELINE_SOURCE": "push"},
    "feature push": {"CI_COMMIT_BRANCH": "feat/example", "CI_PIPELINE_SOURCE": "push"},
    "merge request": {"CI_PIPELINE_SOURCE": "merge_request_event"},
    "tag": {"CI_COMMIT_TAG": "v9.9.9", "CI_PIPELINE_SOURCE": "push"},
    "image rebuild schedule": {
        "CI_COMMIT_BRANCH": "main",
        "CI_PIPELINE_SOURCE": "schedule",
        "CI_IMAGE_REBUILD": "true",
    },
    "credential schedule": {
        "CI_COMMIT_BRANCH": "main",
        "CI_PIPELINE_SOURCE": "schedule",
        "CREDENTIAL_CHECK": "true",
        "PUBLISH_GITHUB": "true",
    },
    "credential schedule on develop": {
        "CI_COMMIT_BRANCH": "develop",
        "CI_PIPELINE_SOURCE": "schedule",
        "CREDENTIAL_CHECK": "true",
        "PUBLISH_GITHUB": "true",
    },
}
"""Predefined variables of each pipeline type; ``CI_DEFAULT_BRANCH`` is added to all.

Merge request and tag pipelines leave ``CI_COMMIT_BRANCH`` unset, as GitLab does.
The credential schedules turn the mirror jobs on (``PUBLISH_GITHUB``), the case in
which an unguarded one would start.
"""


class _Reference(NamedTuple):
    """A GitLab ``!reference [a, b, ...]`` tag, resolved after all files are merged.

    Attributes:
        path (tuple[str, ...]): Keys from the top of the merged configuration.
    """

    path: tuple[str, ...]


class _Undecidable(Exception):
    """A rule matched on ``if:`` but also depends on ``changes:`` or ``exists:``."""


class _Loader(yaml.SafeLoader):
    """SafeLoader that turns ``!reference`` into a `_Reference`."""


def _construct_reference(loader: yaml.SafeLoader, node: yaml.Node) -> _Reference:
    """Build a `_Reference` from the sequence node of a ``!reference`` tag.

    Args:
        loader (yaml.SafeLoader): The active loader.
        node (yaml.Node): The tagged sequence node.

    Returns:
        _Reference: The referenced key path.
    """
    assert isinstance(node, yaml.SequenceNode), "!reference must tag a sequence"
    return _Reference(tuple(str(item) for item in loader.construct_sequence(node)))


_Loader.add_constructor("!reference", _construct_reference)


def _load_config() -> dict[str, Any]:
    """Merge ``.gitlab-ci.yml`` and every ``.gitlab/*.yml`` into one mapping.

    Returns:
        dict[str, Any]: Top-level keys of all files, ``!reference`` still unresolved.

    Raises:
        AssertionError: When two files define the same job or anchor; only global
            ``variables`` are merged across files, as GitLab does.
    """
    merged: dict[str, Any] = {}
    for path in [ROOT / ".gitlab-ci.yml", *sorted((ROOT / ".gitlab").glob("*.yml"))]:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader) or {}
        for key, value in document.items():
            if key == "variables":
                merged.setdefault(key, {}).update(value)
                continue
            assert key not in merged, f"{key} is defined twice (again in {path.name})"
            merged[key] = value
    return merged


def _resolve(value: Any, config: dict[str, Any]) -> Any:
    """Replace every `_Reference` in ``value`` by the referenced value, recursively.

    Args:
        value (Any): A loaded YAML value.
        config (dict[str, Any]): The merged configuration the references point into.

    Returns:
        Any: ``value`` without references.
    """
    if isinstance(value, _Reference):
        target: Any = config
        for key in value.path:
            target = target[key]
        return _resolve(target, config)
    if isinstance(value, dict):
        return {key: _resolve(item, config) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, config) for item in value]
    return value


def _flatten(rules: list[Any]) -> list[dict[str, Any]]:
    """Flatten nested rule lists, as GitLab does for a ``!reference`` inside ``rules:``.

    Args:
        rules (list[Any]): Resolved ``rules:`` entries, possibly nested.

    Returns:
        list[dict[str, Any]]: The rules in order.
    """
    flat: list[dict[str, Any]] = []
    for rule in rules:
        if isinstance(rule, list):
            flat.extend(_flatten(rule))
        else:
            assert isinstance(rule, dict), f"unexpected rule {rule!r}"
            flat.append(rule)
    return flat


def _jobs() -> dict[str, dict[str, Any]]:
    """Every job of the pipeline with references resolved, ``extends:`` merged.

    ``extends:`` is merged key by key, the job's own keys winning; nested mappings
    are not deep-merged because no job here relies on that.

    Returns:
        dict[str, dict[str, Any]]: Job name to job definition, ``rules`` flattened.
    """
    config = _load_config()
    jobs: dict[str, dict[str, Any]] = {}
    for name, raw in config.items():
        if name in _RESERVED or name.startswith("."):
            continue
        assert isinstance(raw, dict), name
        job: dict[str, Any] = {}
        bases = raw.get("extends", [])
        for base in [bases] if isinstance(bases, str) else bases:
            job.update(config[base])
        job.update(raw)
        job = _resolve(job, config)
        if "rules" in job:
            job["rules"] = _flatten(job["rules"])
        assert "only" not in job, f"{name}: only: is not supported"
        assert "except" not in job, f"{name}: except: is not supported"
        jobs[name] = job
    return jobs


_TOKEN = re.compile(
    r"""\s*(?:
        (?P<var>\$[A-Za-z_][A-Za-z0-9_]*)
      | "(?P<dq>[^"]*)"
      | '(?P<sq>[^']*)'
      | /(?P<regex>(?:\\/|[^/])*)/
      | (?P<op>==|!=|=~|&&|\|\|)
    )""",
    re.VERBOSE,
)


class _Token(NamedTuple):
    """One lexical token of a rule expression.

    Attributes:
        kind (str): ``var``, ``str``, ``regex`` or ``op``.
        text (str): Variable name without ``$``, string or regex body, or operator.
    """

    kind: str
    text: str


def _tokens(expression: str) -> Iterator[_Token]:
    """Split a rule expression into tokens.

    Args:
        expression (str): The ``if:`` text.

    Yields:
        _Token: The tokens, left to right.

    Raises:
        ValueError: On any character the evaluator does not know, parentheses included.
    """
    position = 0
    while position < len(expression.rstrip()):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise ValueError(f"cannot parse rule expression {expression!r} at {position}")
        position = match.end()
        kind = match.lastgroup
        assert kind is not None
        match kind:
            case "var":
                yield _Token("var", match.group(kind)[1:])
            case "dq" | "sq":
                yield _Token("str", match.group(kind))
            case "regex":
                yield _Token("regex", match.group(kind).replace("\\/", "/"))
            case _:
                yield _Token("op", match.group(kind))


def _value(token: _Token, variables: dict[str, str]) -> str | None:
    """The value of an operand token; an unset variable is ``None``.

    Args:
        token (_Token): A ``var`` or ``str`` token.
        variables (dict[str, str]): The pipeline's variables.

    Returns:
        str | None: The operand's value.

    Raises:
        ValueError: When ``token`` is not an operand.
    """
    match token.kind:
        case "var":
            return variables.get(token.text)
        case "str":
            return token.text
        case _:
            raise ValueError(f"expected a variable or string, got {token.text!r}")


def _comparison(operands: list[_Token], variables: dict[str, str]) -> bool:
    """Evaluate one ``&&``-free, ``||``-free comparison.

    Args:
        operands (list[_Token]): ``[var]`` or ``[left, op, right]``.
        variables (dict[str, str]): The pipeline's variables.

    Returns:
        bool: Whether the comparison holds.

    Raises:
        ValueError: On any other shape or operator.
    """
    match operands:
        case [_Token(kind="var", text=name)]:
            return bool(variables.get(name))
        case [left, _Token(kind="op", text="=="), right]:
            return _value(left, variables) == _value(right, variables)
        case [left, _Token(kind="op", text="!="), right]:
            return _value(left, variables) != _value(right, variables)
        case [_Token(kind="var") as left, _Token(kind="op", text="=~"), _Token(kind="regex") as r]:
            subject = _value(left, variables)
            return subject is not None and re.search(r.text, subject) is not None
        case _:
            raise ValueError(f"unsupported comparison {[t.text for t in operands]!r}")


def evaluate(expression: str, variables: dict[str, str]) -> bool:
    """Evaluate a GitLab ``rules:if`` expression; ``&&`` binds tighter than ``||``.

    Args:
        expression (str): The ``if:`` text.
        variables (dict[str, str]): The pipeline's variables; absent means unset.

    Returns:
        bool: Whether the expression holds.

    Raises:
        ValueError: On any construct outside the supported grammar.
    """
    disjuncts: list[list[list[_Token]]] = [[[]]]
    for token in _tokens(expression):
        match token:
            case _Token(kind="op", text="||"):
                disjuncts.append([[]])
            case _Token(kind="op", text="&&"):
                disjuncts[-1].append([])
            case _:
                disjuncts[-1][-1].append(token)
    values = [[_comparison(operands, variables) for operands in c] for c in disjuncts]
    return any(all(conjunct) for conjunct in values)


def _variables(pipeline: str) -> dict[str, str]:
    """The predefined variables of a pipeline type from `PIPELINES`.

    Args:
        pipeline (str): A key of `PIPELINES`.

    Returns:
        dict[str, str]: Its variables plus ``CI_DEFAULT_BRANCH=main``.
    """
    return {"CI_DEFAULT_BRANCH": "main", **PIPELINES[pipeline]}


def job_when(job: dict[str, Any], pipeline: str) -> str | None:
    """How a job enters a pipeline: its effective ``when``, or ``None`` when it is absent.

    The first rule whose ``if:`` holds decides; ``when: never`` means absent. A job
    without ``rules:`` is always added with its own ``when``.

    Args:
        job (dict[str, Any]): A job from `_jobs`.
        pipeline (str): A key of `PIPELINES`.

    Returns:
        str | None: ``on_success``, ``manual`` and so on, or ``None``.

    Raises:
        _Undecidable: When the deciding rule also has ``changes:`` or ``exists:``.
    """
    default = job.get("when", "on_success")
    if "rules" not in job:
        return default
    variables = _variables(pipeline)
    for rule in job["rules"]:
        if "if" in rule and not evaluate(rule["if"], variables):
            continue
        if "changes" in rule or "exists" in rule:
            raise _Undecidable(f"rule {rule!r} depends on the repository contents")
        when = rule.get("when", default)
        return None if when == "never" else when
    return None


def _needed_jobs(jobs: dict[str, dict[str, Any]], name: str) -> set[str]:
    """Every job ``name`` needs without ``optional: true``, transitively.

    Args:
        jobs (dict[str, dict[str, Any]]): All jobs.
        name (str): The job to start from.

    Returns:
        set[str]: The needed jobs, ``name`` excluded.
    """
    found: set[str] = set()
    stack = [name]
    while stack:
        for need in jobs[stack.pop()].get("needs", []):
            entry = {"job": need} if isinstance(need, str) else need
            if entry.get("optional") or entry["job"] in found:
                continue
            found.add(entry["job"])
            stack.append(entry["job"])
    return found


@pytest.fixture(scope="module")
def jobs() -> dict[str, dict[str, Any]]:
    """All jobs of the merged, resolved configuration."""
    return _jobs()


@pytest.mark.parametrize(
    ("expression", "variables", "expected"),
    [
        ('$A == "x"', {"A": "x"}, True),
        ('$A == "x"', {"A": "xx"}, False),
        ('$A == "x"', {}, False),
        ('$A != "x"', {}, True),
        ('$A != "x"', {"A": "x"}, False),
        ("$A == $B", {"A": "m", "B": "m"}, True),
        ("$A == $B", {"A": "m", "B": "n"}, False),
        ("$A", {"A": "x"}, True),
        ("$A", {"A": ""}, False),
        ("$A", {}, False),
        ("$A =~ /^release\\//", {"A": "release/1"}, True),
        ("$A =~ /^release\\//", {"A": "xrelease/1"}, False),
        ("$A =~ /^release\\//", {}, False),
        ('$A == "x" || $B && $C', {"A": "x"}, True),
        ('$A == "x" || $B && $C', {"B": "1"}, False),
        ('$A == "x" || $B && $C', {"B": "1", "C": "1"}, True),
        ('$A == "x" && $B || $C', {"C": "1"}, True),
    ],
)
def test_evaluator_semantics(expression: str, variables: dict[str, str], expected: bool) -> None:
    assert evaluate(expression, variables) is expected


@pytest.mark.parametrize(
    "expression",
    ['($A == "x")', '$A == "x" &', '"x"', '$A =~ "x"', "$A !~ /x/", "$A == ", "$A $B", "&& $A"],
)
def test_evaluator_rejects_unsupported_expressions(expression: str) -> None:
    with pytest.raises(ValueError, match=r"cannot parse|unsupported|expected"):
        evaluate(expression, {"A": "x", "B": "y"})


def test_every_rule_expression_in_the_repo_parses(jobs: dict[str, dict[str, Any]]) -> None:
    workflow = _resolve(_load_config()["workflow"], _load_config())["rules"]
    expressions = [rule["if"] for rule in workflow if "if" in rule]
    for job in jobs.values():
        expressions += [rule["if"] for rule in job.get("rules", []) if "if" in rule]
    assert len(expressions) > 30
    for expression in expressions:
        for pipeline in PIPELINES:
            evaluate(expression, _variables(pipeline))


@pytest.mark.parametrize("name", ["test:python:pytest", "build:ext:dev"])
def test_job_carries_the_develop_rule(jobs: dict[str, dict[str, Any]], name: str) -> None:
    rules = jobs[name]["rules"]
    assert rules[0] == {"if": '$CI_IMAGE_REBUILD == "true"', "when": "never"}
    assert {"if": '$CI_COMMIT_BRANCH == "develop"'} in rules


def test_develop_push_runs_pytest_and_everything_it_needs(
    jobs: dict[str, dict[str, Any]],
) -> None:
    required = {"setup", "build:ext:dev", "test:python:pytest"}
    required |= _needed_jobs(jobs, "test:python:pytest")
    assert {"setup", "build:ext:dev"} <= _needed_jobs(jobs, "test:python:pytest")
    absent = {name: job_when(jobs[name], "develop push") for name in sorted(required)}
    assert all(when == "on_success" for when in absent.values()), absent


@pytest.mark.parametrize("pipeline", ["develop web", "develop schedule", "develop api"])
def test_other_develop_pipelines_run_pytest(jobs: dict[str, dict[str, Any]], pipeline: str) -> None:
    for name in ("build:ext:dev", "test:python:pytest"):
        assert job_when(jobs[name], pipeline) == "on_success", (name, pipeline)


def test_pytest_keeps_its_junit_report(jobs: dict[str, dict[str, Any]]) -> None:
    artifacts = jobs["test:python:pytest"]["artifacts"]
    assert artifacts["reports"]["junit"] == "reports/junit-python.xml"
    assert "reports/junit-python.xml" in artifacts["paths"]
    assert artifacts["when"] == "always"


def test_publish_needs_pytest(jobs: dict[str, dict[str, Any]]) -> None:
    needs = jobs["dev-wheel:publish"]["needs"]
    assert {"job": "test:python:pytest", "artifacts": False, "optional": True} in needs


@pytest.mark.parametrize("pipeline", list(PIPELINES))
def test_automatic_publish_has_pytest_in_its_pipeline(
    jobs: dict[str, dict[str, Any]],
    pipeline: str,
) -> None:
    publish = job_when(jobs["dev-wheel:publish"], pipeline)
    if publish in _AUTOMATIC:
        assert job_when(jobs["test:python:pytest"], pipeline) == "on_success", pipeline
    else:
        assert publish in {None, "manual"}, (pipeline, publish)


@pytest.mark.parametrize("pipeline", list(PIPELINES))
def test_publish_starts_on_its_own_only_on_develop_push(
    jobs: dict[str, dict[str, Any]],
    pipeline: str,
) -> None:
    automatic = job_when(jobs["dev-wheel:publish"], pipeline) in _AUTOMATIC
    assert automatic is (pipeline == "develop push"), pipeline


def test_publish_has_one_automatic_rule(jobs: dict[str, dict[str, Any]]) -> None:
    rules = jobs["dev-wheel:publish"]["rules"]
    automatic = [rule for rule in rules if rule.get("when", "on_success") in _AUTOMATIC]
    assert automatic == [{"if": '$CI_COMMIT_BRANCH == "develop" && $CI_PIPELINE_SOURCE == "push"'}]


@pytest.mark.parametrize(
    "name",
    [
        "build:docs",
        "pages",
        "coverage:rust-lcov",
        "coverage:atlas",
        "test:python:rust-cov",
        "build:report_html",
        "build:report_html:solo",
        "build:report_html:bundle",
        "preview-artifacts",
    ],
)
def test_heavy_jobs_stay_off_develop_push(jobs: dict[str, dict[str, Any]], name: str) -> None:
    assert job_when(jobs[name], "develop push") is None, name
