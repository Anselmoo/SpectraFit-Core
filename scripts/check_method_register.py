#!/usr/bin/env python3
r"""Check the register of numerical methods against the source tree.

``scripts/method_register.toml`` has one ``[[method]]`` entry per numerical
method, with its literature reference, implementation, oracle test and licences.
Files that hold no numerical method are listed as ``[[exempt]]`` with a reason.

**What fails.**

1. The register cannot be read, or an entry breaks the schema: a required field is
   missing or empty, a key is unknown, or ``doi`` does not match
   ``reference_status``. ``verified`` needs a DOI, every other status an empty one.
2. Two entries share an id, or two exemptions a path.
3. An ``implementation`` or ``oracle_test`` names a file that does not exist, or a
   name that is not defined in it. A name in a comment or a string is no
   definition.
4. An ``implementation`` is test code, lies outside of the covered files, or stands
   under a ``#[cfg(...)]`` that a normal build need not fulfil.
5. An ``oracle_test`` is not a test. In Rust it needs ``#[test]`` and no
   ``#[ignore]``, also none in a ``#[cfg_attr(...)]``, and every ``#[cfg(...)]`` on it
   and on the modules around it must hold in a plain test build. In Python it is a
   ``test*`` function, alone or in a ``Test*`` class, of a file that pytest collects,
   and no fixture.
6. A covered file is in no entry and not exempt. Covered are the Rust files under
   ``crates/*/src`` that a normal build can contain and the modules of
   ``python/spectrafit_core``. An entry covers the file of its ``implementation``
   and its ``extra_files``.
7. A variant of an enum in ``VARIANT_ENUMS`` is in the ``variants`` of no entry.
8. An exemption, an extra file or a variant is stale, that is, names nothing that
   is covered, or a file is both exempt and part of an entry.
9. A tracked file under ``crates`` or ``python`` names the book *Numerical Recipes*
   or one of its authors with a distinctive name. The project uses no code from it.
10. A covered Rust file loads code by ``include!`` or ``#[path = "..."]``, which could
    bring in a file that is not covered. ``include_str!`` and ``include_bytes!`` load
    data and are allowed.

**Conditions.** ``test`` holds in a test build only. The features in
``BUILD_FEATURES`` are on in a normal build, but not in the test build of the crate
alone. They go by their name alone: ``spectrafit-graph`` has a feature ``testing``
too, which the extension leaves off, and code behind it passes as an
implementation. For another feature, a target or an unknown predicate the answer is open,
and an open condition is refused. A condition on the ``mod name;`` that loads a file
counts for the whole file.

**References.** ``path::name``, with ``::`` between the parts of a nested name:
``src/a.rs::Type::method``, ``src/a.rs::Enum::Variant``,
``src/a.rs::tests::test_name``, ``test_a.py::TestClass::test_name``.

**Limits.** A new method inside a file that is already registered is not seen.
The check cannot tell whether a reference fits the code or an oracle is
independent; the ``notes`` say so where it is not. It does not run the tests and
does not see markers with which pytest skips or deselects one. Rule 9 finds
names only: copied code without a mention passes.

Not looked at are crates outside of ``crates/*`` and code in other languages. An
enum of ``VARIANT_ENUMS``, or a function named in the register, that is replaced on
purpose by another one of the same name passes. The check does not see a fixture
under an imported alias, or what a macro or a build script generates.

The reading of Rust source, and which files only a test build contains, come from
``check_no_new_unwrap.py``. Pydantic is needed, so run the script in the project
environment: ``uv run python scripts/check_method_register.py``.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal, NamedTuple, Self

from check_no_new_unwrap import (
    Declaration,
    RustFile,
    Source,
    _module_file,
    _test_only_files,
)
from publish_exclusions import git_paths
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

REPO: Final = Path(__file__).resolve().parents[1]
REGISTER: Final = "scripts/method_register.toml"

#: The enums whose every variant needs an entry, by the file that defines them.
VARIANT_ENUMS: Final = {
    "Solver": "crates/spectrafit-solver/src/dispatch.rs",
    "WeightFn": "crates/spectrafit-solver/src/irls.rs",
}

#: The Cargo features that the published extension turns on. ``spectrafit-models`` has
#: the check of the Jacobians, which users can call, behind ``testing``.
BUILD_FEATURES: Final = frozenset({"testing"})

_DOI: Final = re.compile(r"10\.\d{4,9}/\S+")
_REFERENCE: Final = re.compile(r"[^:\s]+\.(?:rs|py)(?:::[A-Za-z_]\w*)+")
#: The title may be wrapped over two comment lines.
_BOOK: Final = re.compile(
    r"numerical[\s/!*#_-]+recipes?\b|\b(?:teukolsky|vetterling|flannery)\b",
    re.IGNORECASE,
)


def _inside_repository(value: str) -> str:
    """Refuse a path that is absolute or leaves the repository.

    Args:
        value (str): A path, or a reference that starts with one.

    Returns:
        str: The unchanged text.

    Raises:
        ValueError: The path is absolute or contains ``..``.
    """
    path = PurePosixPath(value.partition("::")[0])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{value!r}: the path must be relative and stay in the repository")
    return value


def _is_reference(value: str) -> str:
    """Refuse a text that is not ``path.rs::name`` or ``path.py::name``.

    Args:
        value (str): The text of an ``implementation`` or ``oracle_test``.

    Returns:
        str: The unchanged text.

    Raises:
        ValueError: The text has another form.
    """
    if _REFERENCE.fullmatch(value) is None:
        raise ValueError(f"{value!r} is not of the form path/to/file.rs::name or file.py::name")
    return _inside_repository(value)


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Line = Annotated[Text, StringConstraints(pattern=r"^[^\n]+$")]
SourcePath = Annotated[Line, AfterValidator(_inside_repository)]
Reference = Annotated[Line, AfterValidator(_is_reference)]


class Method(BaseModel):
    """One numerical method.

    Attributes:
        id (str): Lower-case slug, unique in the register.
        title (str): What the method is, in a few words.
        reference (str): The literature reference in full.
        doi (str): The DOI of the reference; empty unless it is verified.
        reference_status (Literal['verified', 'unverified', 'no-doi']): ``verified``: the
            record of the DOI was fetched and matches the reference. ``unverified``: there
            is a reference but no DOI with a matching record. ``no-doi``: the reference
            has none.
        implementation (str): ``path::name`` of the code that does the method.
        oracle_test (str): ``path::name`` of the test against an independent answer.
        licence (str): Licence of the implementation, and what is ported from elsewhere.
        oracle_licence (str): Licence of what the test compares with.
        notes (str): Scope, caveats, and whether the oracle is independent.
        extra_files (tuple[str, ...]): Further files that belong to the method.
        variants (tuple[str, ...]): The ``Enum::Variant`` that select the method.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    title: Line
    reference: Text
    doi: str
    reference_status: Literal["verified", "unverified", "no-doi"]
    implementation: Reference
    oracle_test: Reference
    licence: Text
    oracle_licence: Text
    notes: Text
    extra_files: tuple[SourcePath, ...] = ()
    variants: tuple[Line, ...] = ()

    @model_validator(mode="after")
    def _doi_matches_status(self) -> Self:
        """Tie ``doi`` to ``reference_status``.

        Returns:
            Self: The unchanged entry.

        Raises:
            ValueError: A verified reference has no DOI, or another one has one.
        """
        match self.reference_status:
            case "verified":
                if _DOI.fullmatch(self.doi) is None:
                    raise ValueError("a verified reference needs a doi like 10.1234/suffix")
            case "unverified" | "no-doi":
                if self.doi:
                    raise ValueError(f"doi must be empty for the status {self.reference_status}")
        return self


class Exemption(BaseModel):
    """A covered file without a numerical method.

    Attributes:
        path (str): The file.
        reason (str): Why it needs no entry, in one line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: SourcePath
    reason: Line


class Register(BaseModel):
    """The register file.

    Attributes:
        method (tuple[Method, ...]): The ``[[method]]`` entries.
        exempt (tuple[Exemption, ...]): The ``[[exempt]]`` entries.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: tuple[Method, ...] = ()
    exempt: tuple[Exemption, ...] = ()


class Build(NamedTuple):
    """The builds that are certain to contain a piece of Rust code.

    Attributes:
        tested (bool): Whether every plain test build contains it.
        shipped (bool): Whether every normal build contains it.
    """

    tested: bool = True
    shipped: bool = True

    def within(self, outer: Build) -> Build:
        """Return the builds that contain both this code and what is around it.

        Args:
            outer (Build): The builds of the code around it.

        Returns:
            Build: Those that both have.
        """
        return Build(self.tested and outer.tested, self.shipped and outer.shipped)


EVERY_BUILD: Final = Build()


class Definition(BaseModel):
    """A name that a source file defines.

    Attributes:
        name (str): The name with those of the items around it, joined by ``::``.
        is_test_code (bool): Whether only a test build contains it.
        runs_as_test (bool): Whether it is a test that a normal test run executes.
        is_tested (bool): Whether every plain test build contains it.
        is_shipped (bool): Whether every normal build contains it.
        is_variant (bool): Whether it is a variant of an enum.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    is_test_code: bool
    runs_as_test: bool
    is_tested: bool = True
    is_shipped: bool = True
    is_variant: bool = False


class RustItems(RustFile):
    """The items that a Rust file defines, function bodies left out."""

    def __init__(self, source: str, build: Build = EVERY_BUILD) -> None:
        """Read ``source``.

        Args:
            source (str): The text of a Rust file.
            build (Build): The builds that load the file.
        """
        super().__init__(source)
        self.build = build

    def definitions(self) -> list[Definition]:
        """Return every named item, enum variant and method of the file.

        Returns:
            list[Definition]: They in the order of the source. A name can occur
                twice, under two ``#[cfg(...)]``.
        """
        return list(self._items(0, len(self.tokens), "", self.build))

    def code_loads(self) -> list[tuple[int, str]]:
        """List where code outside of tests loads other code in a way that is refused.

        Returns:
            list[tuple[int, str]]: The line and the form of each ``include!`` and
                ``#[path = ...]``.
        """
        found: list[tuple[int, str]] = []
        for index, token in enumerate(self.tokens):
            if self.in_test[index]:
                continue
            match token.text, self.text(index + 1), self.text(index + 2):
                case "include", "!", _:
                    found.append((self._line(token.pos), "include!"))
                case "#", "[", ("path" | "cfg_attr") if self._sets_path(index + 1):
                    found.append((self._line(token.pos), "#[path]"))
        return found

    def _sets_path(self, opener: int) -> bool:
        """Say whether the attribute in the bracket at ``opener`` gives a module its file."""
        inside = range(opener + 1, self.closer[opener])
        return any(self.text(i) == "path" and self.text(i + 1) == "=" for i in inside)

    def _items(self, index: int, end: int, prefix: str, outer: Build) -> Iterator[Definition]:
        """Yield the items from ``index`` to ``end``, each name behind ``prefix``.

        Args:
            index (int): The first token.
            end (int): The token after the last one.
            prefix (str): The names of the items around them.
            outer (Build): The builds that contain the code around them.

        Yields:
            Definition: The next item.
        """
        attributes: set[str] = set()
        build = outer
        while index < end:
            word, name = self.text(index), self.text(index + 1)
            inner = prefix + name + "::"
            match word:
                case "#" if name == "!":
                    outer = build = self._condition(index + 3).within(outer)
                    index = self._next(index + 2)
                    continue
                case "#":
                    attributes.add(self.text(index + 2))
                    build = self._condition(index + 2).within(build)
                    index = self._next(index + 1)
                    continue
                case "fn":
                    yield self._definition(index, prefix, attributes, build)
                    index = self._body_item_end(index)
                case "mod" | "trait":
                    yield self._definition(index, prefix, set(), build)
                    yield from self._body(index, inner, build)
                    index = self._body_item_end(index)
                case "enum":
                    yield self._definition(index, prefix, set(), build)
                    yield from self._variants(index, inner)
                    index = self._body_item_end(index)
                case "struct":
                    yield self._definition(index, prefix, set(), build)
                    index = self._body_item_end(index)
                case "impl":
                    owner = prefix + self._implemented_type(index) + "::"
                    yield from self._body(index, owner, build)
                    index = self._body_item_end(index)
                case "const" | "static" | "type" if name not in {"fn", "unsafe", "extern", "async"}:
                    yield self._definition(index + (name == "mut"), prefix, set(), build)
                    index = self._semicolon_end(index)
                case "use":
                    index = self._semicolon_end(index)
                case _:
                    index = self._next(index)
                    continue
            attributes = set()
            build = outer

    def _condition(self, index: int) -> Build:
        """Return the builds in which the attribute whose name is at ``index`` keeps its item.

        A ``cfg_attr`` that may add ``ignore`` or ``cfg`` leaves both open.
        """
        match self.text(index), self.text(index + 1):
            case "cfg", "(":
                return Build(
                    tested=self._holds(index + 2, is_test=True) is True,
                    shipped=self._holds(index + 2, is_test=False) is True,
                )
            case "cfg_attr", "(":
                words = {self.text(i) for i in range(index + 2, self.closer[index + 1])}
                is_open = not words.isdisjoint({"ignore", "cfg", "cfg_attr"})
                return Build(tested=not is_open, shipped=not is_open)
            case _:
                return EVERY_BUILD

    def _holds(self, index: int, *, is_test: bool) -> bool | None:
        """Say whether the ``cfg`` predicate at ``index`` holds in a build.

        Args:
            index (int): The first token of the predicate.
            is_test (bool): Whether it is the test build of the crate or a normal one.

        Returns:
            bool | None: ``None`` when it depends on more than that.
        """
        match self.text(index), self.text(index + 1), self.text(index + 2):
            case "test", "," | ")", _:
                return is_test
            case "feature", "=", name if name.strip('"') in BUILD_FEATURES and not is_test:
                return True
            case ("all" | "any" | "not") as operator, "(", _:
                arguments = self._arguments(index + 1)
                parts = {self._holds(part, is_test=is_test) for part in arguments}
                return self._combined(operator, parts)
            case _:
                return None

    @staticmethod
    def _combined(operator: str, parts: set[bool | None]) -> bool | None:
        """Combine the parts of a predicate, each true, false or ``None`` for open.

        ==========  ==========================  ==========================  =====
        operator    true                        false                       open
        ==========  ==========================  ==========================  =====
        ``all``     no part is false or open    a part is false             other
        ``any``     a part is true              no part is true or open     other
        ``not``     its part is false           its part is true            other
        ==========  ==========================  ==========================  =====
        """
        match operator:
            case "all":
                decisive = False
            case "any":
                decisive = True
            case _:
                part = next(iter(parts), None)
                return None if part is None else not part
        if decisive in parts:
            return decisive
        return None if None in parts else not decisive

    def _definition(
        self,
        index: int,
        prefix: str,
        attributes: set[str],
        build: Build,
    ) -> Definition:
        """Describe the item whose keyword is at ``index``."""
        is_test = "test" in attributes and "ignore" not in attributes
        return Definition(
            name=prefix + self.text(index + 1),
            is_test_code=bool(self.in_test[index]),
            runs_as_test=is_test and build.tested,
            is_tested=build.tested,
            is_shipped=build.shipped,
        )

    def _opening_brace(self, index: int) -> int | None:
        """Return the index of the ``{`` of the item at ``index``, if it has a body."""
        while self.text(index) not in {"", "{", ";"}:
            index = self._skip_generics(index) if self.text(index) == "<" else self._next(index)
        return index if self.text(index) == "{" else None

    def _body(self, index: int, prefix: str, build: Build) -> Iterator[Definition]:
        """Yield the items in the body of the item at ``index``."""
        opener = self._opening_brace(index)
        if opener is not None:
            yield from self._items(opener + 1, self.closer[opener], prefix, build)

    def _variants(self, index: int, prefix: str) -> Iterator[Definition]:
        """Yield the variants of the enum whose keyword is at ``index``."""
        opener = self._opening_brace(index)
        if opener is None:
            return
        for start in self._arguments(opener):
            name = self.text(self._attributes(start).end)
            is_test_code = bool(self.in_test[start])
            yield Definition(
                name=prefix + name,
                is_test_code=is_test_code,
                runs_as_test=False,
                is_variant=True,
            )

    def _implemented_type(self, index: int) -> str:
        """Return the name of the type an ``impl`` at ``index`` belongs to.

        It is the last word outside of ``<...>`` before the body, or before
        ``where``, and after ``for`` if there is one.
        """
        name, index = "", index + 1
        while self.text(index) not in {"", "{", "where"}:
            if self.text(index) == "<":
                index = self._skip_generics(index)
                continue
            if self.tokens[index].kind == "word":
                name = self.text(index)
            index = self._next(index)
        return name


def rust_definitions(source: str, build: Build = EVERY_BUILD) -> list[Definition]:
    """List what a Rust file defines.

    Args:
        source (str): The text of the file.
        build (Build): The builds that load the file.

    Returns:
        list[Definition]: Its items, enum variants and methods.
    """
    return RustItems(source, build).definitions()


def _is_fixture(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Say whether a function is a pytest fixture, by the last word of its decorators."""
    for decorator in node.decorator_list:
        match decorator.func if isinstance(decorator, ast.Call) else decorator:
            case ast.Name(id="fixture") | ast.Attribute(attr="fixture"):
                return True
    return False


def python_definitions(source: str, *, collected: bool = True) -> list[Definition]:
    """List what a Python file defines.

    Args:
        source (str): The text of the file.
        collected (bool): Whether pytest collects the file.

    Returns:
        list[Definition]: Its functions and classes, and those inside of classes.

    Raises:
        SyntaxError: The text is not Python.
    """

    def walk(body: list[ast.stmt], prefix: str, *, is_suite: bool) -> Iterator[Definition]:
        for node in body:
            match node:
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    is_test = is_suite and name.startswith("test") and not _is_fixture(node)
                    yield Definition(name=prefix + name, is_test_code=is_test, runs_as_test=is_test)
                case ast.ClassDef(name=name):
                    yield Definition(name=prefix + name, is_test_code=False, runs_as_test=False)
                    suite = is_suite and name.startswith("Test")
                    yield from walk(node.body, f"{prefix}{name}::", is_suite=suite)

    return list(walk(ast.parse(source).body, "", is_suite=collected))


def file_definitions(path: Path, build: Build = EVERY_BUILD) -> list[Definition]:
    """List what a source file defines.

    Args:
        path (Path): A ``.rs`` or ``.py`` file.
        build (Build): The builds that load the file, for Rust.

    Returns:
        list[Definition]: The definitions, by the rules of its language.

    Raises:
        OSError: The file cannot be read.
        SyntaxError: It is not valid Python.
    """
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".rs":
        return rust_definitions(source, build)
    collected = path.name.startswith("test_") or path.stem.endswith("_test")
    return python_definitions(source, collected=collected)


class RustTree:
    """The Rust files of the crates and how they load each other.

    Attributes:
        files (dict[Path, RustItems]): The files under ``src`` and ``tests``.
    """

    def __init__(self, repo: Path) -> None:
        """Read the files.

        Args:
            repo (Path): The root of the checkout, resolved.
        """
        self.files = {
            path.resolve(): RustItems(path.read_text(encoding="utf-8"))
            for place in ("src", "tests")
            for path in repo.glob(f"crates/*/{place}/**/*.rs")
        }
        self._sources = {path: Source([], rust.declarations) for path, rust in self.files.items()}

    def product_files(self, repo: Path) -> set[Path]:
        """List the files of the crates that a normal build can contain.

        Args:
            repo (Path): The root of the checkout, resolved.

        Returns:
            set[Path]: Those under ``src`` that not only a test build loads.
        """
        sources = {
            path: source
            for path, source in self._sources.items()
            if path.relative_to(repo).parts[2] == "src"
        }
        return sources.keys() - _test_only_files(sources)

    def builds(self) -> dict[Path, Build]:
        """Return the builds that load each file.

        A file that nothing loads is the root of a crate or of a test. Any other one is in
        a build when at least one of the files with a ``mod name;`` for it is, and the
        conditions there hold.

        Returns:
            dict[Path, Build]: The builds by file.
        """
        loads = [
            (path, target, build)
            for path, rust in self.files.items()
            for declaration, build in _module_builds(rust)
            if (target := _module_file(path, declaration, self._sources)) is not None
        ]
        loaded = {target for _, target, _ in loads}
        known = {path: Build(path not in loaded, path not in loaded) for path in self.files}
        is_settled = False
        while not is_settled:
            is_settled = True
            for path, target, build in loads:
                here, before = build.within(known[path]), known[target]
                after = Build(before.tested or here.tested, before.shipped or here.shipped)
                if after != before:
                    known[target] = after
                    is_settled = False
        return known


def _module_builds(rust: RustItems) -> Iterator[tuple[Declaration, Build]]:
    """Yield each ``mod name;`` of a file with the builds that contain it.

    One inside of a function or a macro is in no build for certain. Of two with the same
    name, both must be in a build.
    """
    builds: dict[str, Build] = {}
    for item in rust.definitions():
        build = Build(item.is_tested, item.is_shipped)
        builds[item.name] = build.within(builds.get(item.name, EVERY_BUILD))
    for declaration in rust.declarations:
        name = "::".join((*declaration.parents, declaration.name))
        yield declaration, builds.get(name, Build(tested=False, shipped=False))


def load_register(path: Path) -> tuple[Register | None, list[str]]:
    """Read and validate the register.

    Args:
        path (Path): The TOML file.

    Returns:
        tuple[Register | None, list[str]]: The register, or ``None`` and what is
            wrong with it.
    """
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, [f"cannot read the register: {error}"]
    try:
        return Register.model_validate(raw), []
    except ValidationError as error:
        return None, [_schema_problem(raw, item["loc"], item["msg"]) for item in error.errors()]


def _schema_problem(raw: dict[str, object], loc: tuple[int | str, ...], message: str) -> str:
    """Describe one schema error, with the id or path of the entry it is in."""
    match raw.get(str(loc[0])) if loc else None, loc:
        case [list(entries), (table, int(number), *rest)]:
            entry = entries[number]
            name = entry.get("id", entry.get("path")) if isinstance(entry, dict) else None
            field = ".".join(map(str, rest))
            return f"[[{table}]] number {number + 1} ({name}): {field}: {message}"
        case _:
            return f"{'.'.join(map(str, loc))}: {message}"


class Check:
    """The comparison of one register with one checkout.

    Attributes:
        repo (Path): The root of the checkout.
        register (Register): The register.
        covered (set[str]): The files that need an entry or an exemption.
    """

    def __init__(self, repo: Path, register: Register) -> None:
        """Read the list of the covered files.

        Args:
            repo (Path): The root of the checkout.
            register (Register): The register.
        """
        self.repo = repo.resolve()
        self.register = register
        self._rust = RustTree(self.repo)
        self._builds = self._rust.builds()
        self._product = self._rust.product_files(self.repo)
        modules = self.repo.glob("python/spectrafit_core/**/*.py")
        self.covered = {self._name(path) for path in (*self._product, *modules)}
        self._definitions: dict[str, list[Definition] | str] = {}

    def _name(self, path: Path) -> str:
        """Return a path as the register writes it."""
        return path.relative_to(self.repo).as_posix()

    def problems(self) -> list[str]:
        """Return everything that is wrong, rule by rule."""
        rules: tuple[Callable[[], Iterator[str]], ...] = (
            self._duplicates,
            self._references,
            self._files,
            self._variants,
            self._book,
            self._loads,
        )
        return [problem for rule in rules for problem in rule()]

    def _duplicates(self) -> Iterator[str]:
        """Yield the ids and exempt paths that occur more than once."""
        for kind, names in (
            ("id", [method.id for method in self.register.method]),
            ("exemption", [exemption.path for exemption in self.register.exempt]),
        ):
            for name, count in Counter(names).items():
                if count > 1:
                    yield f"duplicate {kind} {name!r}: {count} times"

    def _find(self, reference: str) -> tuple[list[Definition], str]:
        """Look up a reference.

        Args:
            reference (str): ``path::name``.

        Returns:
            tuple[list[Definition], str]: The definitions of that name, and why there
                is none.
        """
        path, _, name = reference.partition("::")
        if path not in self._definitions:
            try:
                file = (self.repo / path).resolve()
                build = self._builds.get(file, EVERY_BUILD)
                self._definitions[path] = file_definitions(file, build)
            except (OSError, SyntaxError, UnicodeDecodeError) as error:
                self._definitions[path] = f"{path} cannot be read: {error}"
        known = self._definitions[path]
        if isinstance(known, str):
            return [], known
        return [item for item in known if item.name == name], f"{path} does not define {name}"

    def _references(self) -> Iterator[str]:
        """Yield the implementations and oracle tests that are not what they should be."""
        for method in self.register.method:
            found, missing = self._find(method.implementation)
            path = method.implementation.partition("::")[0]
            if not found:
                yield f"{method.id}: implementation: {missing}"
            elif path not in self.covered or all(item.is_test_code for item in found):
                yield f"{method.id}: implementation: {method.implementation} is not product code"
            elif not any(item.is_shipped for item in found):
                yield (
                    f"{method.id}: implementation: {method.implementation} stands under a "
                    "condition that a normal build need not fulfil"
                )
            found, missing = self._find(method.oracle_test)
            if not found:
                yield f"{method.id}: oracle_test: {missing}"
            elif not any(item.runs_as_test for item in found):
                yield f"{method.id}: oracle_test: {method.oracle_test} is not a test that runs"

    def _files(self) -> Iterator[str]:
        """Yield the files without an entry, with two roles, or that are not covered."""
        implemented = {m.implementation.partition("::")[0] for m in self.register.method}
        extra = {path: m.id for m in self.register.method for path in m.extra_files}
        exempt = {exemption.path for exemption in self.register.exempt}
        registered = implemented | extra.keys()
        for path in sorted(self.covered - registered - exempt):
            yield f"{path} has no [[method]] entry and no [[exempt]] entry"
        for path in sorted(exempt & registered):
            yield f"{path} is exempt and also part of an entry"
        for path in sorted(exempt - self.covered):
            yield f"stale exemption: {path} is not a covered file"
        for path in sorted(extra.keys() - self.covered):
            yield f"{extra[path]}: stale extra file: {path} is not a covered file"

    def _variants(self) -> Iterator[str]:
        """Yield the variants without an entry, and the names that are no variant."""
        known: set[str] = set()
        for enum, path in VARIANT_ENUMS.items():
            _, missing = self._find(f"{path}::{enum}")
            items = self._definitions[path]
            variants = {
                item.name
                for item in ([] if isinstance(items, str) else items)
                if item.is_variant and item.name.startswith(f"{enum}::")
            }
            if not variants:
                yield f"no variant of {enum} found: {missing}"
            known |= variants
        named = {name: m.id for m in self.register.method for name in m.variants}
        for name in sorted(known - named.keys()):
            yield f"{name} is in the variants of no [[method]] entry"
        for name in sorted(named.keys() - known):
            yield f"{named[name]}: stale variant: {name}"

    def _book(self) -> Iterator[str]:
        """Yield the tracked source files that name *Numerical Recipes*."""
        try:
            tracked = git_paths("ls-files", "-z", "--", "crates", "python", cwd=self.repo)
        except (OSError, subprocess.CalledProcessError) as error:
            yield f"cannot list the tracked files: {error}"
            return
        for name in tracked:
            path = self.repo / name
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in _BOOK.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                yield f"{name}:{line}: names {' '.join(match.group().split())!r} as a source"

    def _loads(self) -> Iterator[str]:
        """Yield where a covered Rust file loads code past the list of the covered files."""
        for path in sorted(self._product):
            for line, form in self._rust.files[path].code_loads():
                yield f"{self._name(path)}:{line}: loads code by {form}, which is not covered"


def main(repo: Path = REPO) -> int:
    """Report everything that is wrong with the register of a checkout.

    Args:
        repo (Path): The root of the checkout.

    Returns:
        int: 0 when the register is complete and correct, otherwise 1.
    """
    register, problems = load_register(repo / REGISTER)
    if register is not None:
        problems = Check(repo, register).problems()
    if register is None or problems:
        print("method-register: FAILED\n", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            f"\nEvery numerical method needs an entry in {REGISTER}; its header says how.",
            file=sys.stderr,
        )
        return 1
    print(f"method-register: OK, {len(register.method)} methods, {len(register.exempt)} exemptions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
