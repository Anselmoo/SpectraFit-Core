#!/usr/bin/env python3
r"""Fail when non-test Rust code under ``crates/*/src`` can panic through ``unwrap``.

A panic inside the compiled extension reaches a Python caller as an internal
error without a usable message. The crates therefore return errors, and the
number of panicking calls outside of tests is zero. This script keeps it there.

**What counts.** A call of ``unwrap``, ``expect``, ``unwrap_err`` or
``expect_err``: all four panic. Both spellings are found, the method call
``x.unwrap()``, also when it is split over several lines, and the path
``Option::unwrap`` or ``Result::unwrap``, also when it is passed as a function.
``unwrap_or``, ``unwrap_or_else`` and ``unwrap_or_default`` do not panic and do
not count.

**What does not count.**

- Comments, doc comments, strings and character literals.
- Code that only a test build contains: an item, field, statement, match arm or
  block under ``#[test]`` or under a ``#[cfg(...)]`` that can only hold in a
  test build, and a file that is reached only through such a ``mod name;``.
  ``#[cfg(all(test, unix))]`` is test code; ``#[cfg(any(test, feature = "x"))]``
  is not, because a normal build can contain it. A ``not(...)`` is never taken
  for test code.
- ``self.expect(...)`` in a file that defines its own ``fn expect`` with a
  ``self`` receiver, such as a parser. The same holds for the other three names.
  Every other receiver in that file still counts.
- The directories ``tests``, ``benches`` and ``examples`` of a crate and its
  build script, which lie outside of ``src``.

**Exceptions.** A call that cannot fail may stay if the line of the method name,
or a comment line directly above it, gives the reason::

    // unwrap-ok: the list was checked to be non-empty above
    let last = items.last().unwrap();

A comment without a reason does not help.

**Limits.** This is a scan of the text, not a compiler. It does not see other
sources of a panic, such as ``panic!`` or an index out of range, and it does not
see ``unwrap`` through an alias of ``Option`` or ``Result``. A test ``cfg`` on
a single generic parameter hides too much, and so does one inside the arguments
of a macro such as ``cfg_if!``; no crate has either. A method name that is passed
into a macro is not seen. A file that no
``mod`` declaration reaches is treated as normal code. Otherwise, where the end
of a test item is unclear, the scan ends it early, so a doubt is reported and not
hidden.

Only the standard library is used, so the script runs without the project
environment. Run it directly, or through the ``no-new-unwrap`` pre-commit hook.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]

PANICKING = frozenset({"unwrap", "expect", "unwrap_err", "expect_err"})

ADVICE = (
    "Return an error instead, or say on this line or the line above why it cannot fail: "
    "`// unwrap-ok: <reason>`."
)
ADVICE_EMPTY = "The `unwrap-ok` comment gives no reason: add one, or return an error instead."

TOKEN = re.compile(
    r"""
      (?P<space>\s+)
    | (?P<line_comment>//[^\n]*)
    | (?P<block_comment>/\*)
    | (?P<string>(?:b|c)?r(?P<hashes>\#*)"(?s:.*?)"(?P=hashes)
        | [bc]?"(?:[^"\\]|\\(?s:.))*")
    | (?P<char>b?'(?:[^'\\\n]|\\u\{[^}]*\}|\\x[0-9a-fA-F]{2}|\\.)')
    | (?P<lifetime>'\w+)
    | (?P<word>(?:r\#)?\w+)
    | (?P<punct>->|=>|::|.)
    """,
    re.VERBOSE,
)
BLOCK_COMMENT_EDGE = re.compile(r"/\*|\*/")
MARKER = re.compile(r"//\s*unwrap-ok:(?P<reason>.*)")

CLOSER_OF = {"(": ")", "[": "]", "{": "}"}
CLOSERS = frozenset(CLOSER_OF.values())
#: Words that may precede the keyword that decides what an item is.
QUALIFIERS = frozenset({"unsafe", "async", "const", "extern", "default", "safe", "auto"})
#: Items that end with their body, or with ``;`` when they have none.
BODY_ITEMS = frozenset({"fn", "mod", "struct", "enum", "union", "trait", "impl"})
#: Items and statements that end only with ``;``.
SEMICOLON_ITEMS = frozenset({"const", "static", "let", "use", "type"})
#: First tokens of an expression that ends with its block.
BLOCK_STARTS = frozenset({"{", "if", "match", "for", "while", "loop", "unsafe", "async", "const"})
#: Tokens after a block that show that the expression goes on.
BLOCK_CONTINUES = frozenset({"else", "=", "in", "?"})


class Token(NamedTuple):
    """One piece of Rust source.

    Attributes:
        kind (str): The name of the group of ``TOKEN`` that matched.
        text (str): The text of the token.
        pos (int): The offset of its first character.
    """

    kind: str
    text: str
    pos: int


class Declaration(NamedTuple):
    """A ``mod name;`` that loads another file.

    Attributes:
        name (str): The name of the module.
        path (str | None): The value of a ``#[path = "..."]`` attribute.
        parents (tuple[str, ...]): The inline modules around the declaration.
        is_test (bool): Whether only a test build contains the declaration.
    """

    name: str
    path: str | None
    parents: tuple[str, ...]
    is_test: bool


class Finding(NamedTuple):
    """A call that must not stay as it is.

    Attributes:
        line (int): The line of the method name, from 1.
        text (str): That line without its indentation.
        advice (str): What to do about it.
    """

    line: int
    text: str
    advice: str


class Source(NamedTuple):
    """What the scan of one file found.

    Attributes:
        findings (list[Finding]): The calls outside of test code.
        declarations (list[Declaration]): The files that this file loads.
    """

    findings: list[Finding]
    declarations: list[Declaration]


class Attribute(NamedTuple):
    """The attributes in front of one item, taken together.

    Attributes:
        end (int): The index of the first token after them.
        is_test (bool): Whether one of them limits the item to test builds.
        path (str | None): The value of a ``#[path = "..."]`` among them.
    """

    end: int
    is_test: bool
    path: str | None


def _block_comment_end(source: str, start: int) -> int:
    """Return the offset after the block comment at ``start``; such comments nest."""
    depth = 0
    for edge in BLOCK_COMMENT_EDGE.finditer(source, start):
        depth += 1 if edge.group() == "/*" else -1
        if depth == 0:
            return edge.end()
    return len(source)


def tokenize(source: str) -> tuple[list[Token], list[Token]]:
    """Split Rust source into tokens.

    Args:
        source (str): The text of a file.

    Returns:
        tuple[list[Token], list[Token]]: The code tokens without white space and
            comments, and the line comments.
    """
    code: list[Token] = []
    comments: list[Token] = []
    pos = 0
    while match := TOKEN.match(source, pos):
        kind = match.lastgroup or ""
        pos = match.end()
        match kind:
            case "space":
                pass
            case "line_comment":
                comments.append(Token(kind, match.group(), match.start()))
            case "block_comment":
                pos = _block_comment_end(source, match.start())
            case _:
                code.append(Token(kind, match.group(), match.start()))
    return code, comments


class RustFile:
    """The tokens of one file and the questions the gate asks about them.

    An index past the last token is allowed everywhere and reads as an empty
    text, so that no look-ahead needs a check of its own.

    Attributes:
        source (str): The text of the file.
        tokens (list[Token]): The code tokens.
        comments (list[Token]): The line comments.
        closer (dict[int, int]): For each opening bracket the index of its partner.
        in_test (bytearray): For each token 1 if only a test build contains it.
        declarations (list[Declaration]): The files that this file loads.
    """

    def __init__(self, source: str) -> None:
        """Read ``source`` and mark its test code.

        Args:
            source (str): The text of a Rust file.
        """
        self.source = source
        self.tokens, self.comments = tokenize(source)
        self.closer = self._match_brackets()
        self.in_test = bytearray(len(self.tokens))
        self.declarations: list[Declaration] = []
        self._walk()

    def text(self, index: int) -> str:
        """Return the text of a token, or ``""`` outside of the file."""
        return self.tokens[index].text if 0 <= index < len(self.tokens) else ""

    def _match_brackets(self) -> dict[int, int]:
        """Pair the brackets; one without a partner reaches to the end of the file."""
        closer: dict[int, int] = {}
        stack: list[int] = []
        for index, token in enumerate(self.tokens):
            if token.kind != "punct":
                continue
            if token.text in CLOSER_OF:
                stack.append(index)
            elif token.text in CLOSERS and stack:
                closer[stack.pop()] = index
        return closer | dict.fromkeys(stack, len(self.tokens))

    def _walk(self) -> None:
        """Mark the test code and collect the module declarations, in one pass."""
        blocks: list[tuple[int, int]] = []
        modules: list[tuple[int, str]] = []
        paths: dict[int, str | None] = {}
        index = 0
        while index < len(self.tokens):
            while blocks and blocks[-1][1] < index:
                blocks.pop()
            while modules and modules[-1][0] < index:
                modules.pop()
            match self.text(index), self.text(index + 1), self.text(index + 2):
                case "#", "[", _:
                    attribute = self._attributes(index)
                    if attribute.is_test:
                        self._mark(index, self._item_end(attribute.end))
                    paths[self._skip_visibility(attribute.end)] = attribute.path
                    index = attribute.end
                    continue
                case "#", "!", "[":
                    if self._limits_to_test(index + 3):
                        self._mark(*(blocks[-1] if blocks else (0, len(self.tokens))))
                    index = self.closer[index + 2]
                case "{", _, _:
                    blocks.append((index, self.closer[index]))
                case "mod", name, "{":
                    modules.append((self.closer[index + 2], name))
                case "mod", name, ";":
                    self.declarations.append(
                        Declaration(
                            name=name.removeprefix("r#"),
                            path=paths.get(index),
                            parents=tuple(parent for _, parent in modules),
                            is_test=bool(self.in_test[index]),
                        ),
                    )
            index += 1

    def _mark(self, start: int, end: int) -> None:
        """Mark the tokens from ``start`` up to, not including, ``end`` as test code."""
        end = min(end, len(self.tokens))
        self.in_test[start:end] = b"\x01" * (end - start)

    def _attributes(self, index: int) -> Attribute:
        """Read all outer attributes from ``index`` on."""
        is_test = False
        path: str | None = None
        while self.text(index) == "#" and self.text(index + 1) == "[":
            is_test = is_test or self._limits_to_test(index + 2)
            if self.text(index + 2) == "path" and self.text(index + 3) == "=":
                path = self.text(index + 4).partition('"')[2].rpartition('"')[0]
            index = self.closer[index + 1] + 1
        return Attribute(index, is_test, path)

    def _limits_to_test(self, index: int) -> bool:
        """Say whether the attribute whose name is at ``index`` is ``test`` or a test ``cfg``."""
        match self.text(index), self.text(index + 1):
            case "test", "]":
                return True
            case "cfg", "(":
                return self._requires_test(index + 2)
            case _:
                return False

    def _requires_test(self, index: int) -> bool:
        """Say whether the ``cfg`` predicate at ``index`` can only hold in a test build.

        ``all`` needs one such part, ``any`` needs every part to be one.
        Everything else, including ``not``, counts as possible in a normal build.
        """
        match self.text(index), self.text(index + 1):
            case "test", "," | ")":
                return True
            case "all", "(":
                return any(map(self._requires_test, self._arguments(index + 1)))
            case "any", "(":
                parts = [self._requires_test(part) for part in self._arguments(index + 1)]
                return bool(parts) and all(parts)
            case _:
                return False

    def _arguments(self, opener: int) -> list[int]:
        """Return the index of the first token of each argument in a bracket."""
        starts: list[int] = []
        index, end = opener + 1, self.closer[opener]
        is_start = True
        while index < end:
            if is_start:
                starts.append(index)
            is_start = self.text(index) == ","
            index = self._next(index)
        return starts

    def _next(self, index: int) -> int:
        """Return the index after a token, or after the whole bracket it opens."""
        return self.closer.get(index, index) + 1

    def _skip_visibility(self, index: int) -> int:
        """Return the index after ``pub`` or ``pub(...)``, if there is one."""
        if self.text(index) != "pub":
            return index
        return self._next(index + 1) if self.text(index + 1) == "(" else index + 1

    def _skip_generics(self, index: int) -> int:
        """Return the index after the ``<...>`` at ``index``, or after ``<`` if it has no end."""
        depth, inner = 0, index
        while inner < len(self.tokens) and self.text(inner) not in CLOSERS | {";"}:
            match self.text(inner):
                case "<":
                    depth += 1
                case ">":
                    depth -= 1
            inner = self._next(inner)
            if depth == 0:
                return inner
        return index + 1

    def _item_end(self, start: int) -> int:
        """Return the index after the item, field, arm or statement at ``start``.

        Nothing is hidden where a macro variable such as ``$item`` follows,
        because its extent is not known.
        """
        if self.text(start) == "$":
            return start
        start = self._skip_visibility(start)
        head = start
        while self.text(head) in QUALIFIERS or (head > start and self._is_string(head)):
            head += 1
        first, keyword = self.text(start), self.text(head)
        is_extern = any(self.text(index) == "extern" for index in range(start, head))
        if keyword == "union" and self.text(head + 1) in {"", ".", "(", "=", ";", ",", ":"}:
            return self._element_end(start)
        if keyword in BODY_ITEMS or is_extern:
            return self._body_item_end(head)
        if first in SEMICOLON_ITEMS and keyword != "{":
            return self._semicolon_end(start)
        if self._starts_block(start):
            return self._block_end(start)
        return self._element_end(start)

    def _is_string(self, index: int) -> bool:
        """Say whether the token at ``index`` is a string."""
        return self.text(index).endswith('"')

    def _starts_block(self, index: int) -> bool:
        """Say whether an expression that ends with its block starts here, label included."""
        return self.text(index) in BLOCK_STARTS or self.text(index).startswith("'")

    def _semicolon_end(self, index: int) -> int:
        """Return the index after the next ``;``, or that of the bracket that ends the block."""
        while index < len(self.tokens) and self.text(index) not in CLOSERS:
            if self.text(index) == ";":
                return index + 1
            index = self._next(index)
        return index

    def _body_item_end(self, index: int) -> int:
        """Return the index after the body of an item, or after ``;`` if it has none.

        Generics are skipped as a whole, because a constant in them may have braces.
        """
        while index < len(self.tokens) and self.text(index) not in CLOSERS:
            match self.text(index):
                case "{" | ";":
                    return self._next(index)
                case "<":
                    index = self._skip_generics(index)
                case _:
                    index = self._next(index)
        return index

    def _goes_on(self, index: int) -> bool:
        """Say whether the expression before ``index``, which ended with ``}``, goes on.

        A single dot is a method call on its value. Two dots start the range
        pattern of the next match arm.
        """
        if self.text(index) == ".":
            return self.text(index + 1) != "."
        return self.text(index) in BLOCK_CONTINUES

    def _block_end(self, index: int) -> int:
        """Return the index after an expression that ends with a block, such as ``if``."""
        while index < len(self.tokens) and self.text(index) not in CLOSERS:
            match self.text(index):
                case ";" | ",":
                    return index + 1
                case "{" if not self._goes_on(self._next(index)):
                    return self._next(index)
                case _:
                    index = self._next(index)
        return index

    def _element_end(self, index: int) -> int:
        """Return the index after a field, variant, match arm, macro call or expression.

        It ends with ``,`` or ``;``, with the block of a match arm, or with the
        braces of a macro call. The comma may come too early inside the type of a
        field. That is harmless, because a type contains no call.
        """
        while index < len(self.tokens) and self.text(index) not in CLOSERS:
            match self.text(index), self.text(index + 1):
                case ((";" | ","), _):
                    return index + 1
                case "=>", _ if self._starts_block(index + 1):
                    return self._block_end(index + 1)
                case "::", "<":
                    index = self._skip_generics(index + 1)
                case "{", _ if "!" in {self.text(index - 1), self.text(index - 2)}:
                    index = self._next(index)
                    if not self._goes_on(index):
                        return index
                case _:
                    index = self._next(index)
        return index

    def _own_methods(self) -> frozenset[str]:
        """Return the panicking names that this file defines itself as methods."""
        return frozenset(
            self.text(index + 1)
            for index, token in enumerate(self.tokens)
            if token.text == "fn"
            and self.text(index + 1) in PANICKING
            and not self.in_test[index]
            and self._takes_self(index + 2)
        )

    def _takes_self(self, index: int) -> bool:
        """Say whether the parameters at ``index``, after generics, start with ``self``."""
        if self.text(index) == "<":
            index = self._skip_generics(index)
        index += 1
        while self.text(index) in {"&", "mut"} or self.text(index).startswith("'"):
            index += 1
        return self.text(index) == "self"

    def _is_panicking(self, index: int, own: frozenset[str]) -> bool:
        """Say whether the token at ``index`` names a panicking call.

        Args:
            index (int): The index of a token.
            own (frozenset[str]): The names that ``self`` has as methods of its own.

        Returns:
            bool: Whether the token is such a call outside of test code.
        """
        name = self.text(index).removeprefix("r#")
        if name not in PANICKING or self.in_test[index]:
            return False
        match self.text(index - 2), self.text(index - 1), self.text(index + 1):
            case "self", ".", "(":
                return name not in own
            case _, ".", "(":
                return True
            case (("Option" | "Result" | ">"), "::", _):
                return True
            case _:
                return False

    def findings(self) -> list[Finding]:
        """Return the calls outside of test code that no comment justifies."""
        own = self._own_methods()
        calls = [i for i in range(len(self.tokens)) if self._is_panicking(i, own)]
        if not calls:
            return []
        lines = self.source.split("\n")
        reasons = self._reasons()
        found: list[Finding] = []
        for index in calls:
            line = self._line(self.tokens[index].pos)
            reason = reasons.get(line)
            if not reason:
                advice = ADVICE if reason is None else ADVICE_EMPTY
                found.append(Finding(line, lines[line - 1].strip(), advice))
        return found

    def _line(self, pos: int) -> int:
        """Return the line of an offset, from 1."""
        return self.source.count("\n", 0, pos) + 1

    def _reasons(self) -> dict[int, str]:
        """Return the reason given for each line that an ``unwrap-ok`` comment covers.

        A comment after code covers its own line, a comment on a line of its own
        the next line. A reason needs at least one letter or digit; otherwise it
        is returned as ``""``.
        """
        reasons: dict[int, str] = {}
        for comment in self.comments:
            marker = MARKER.fullmatch(comment.text.rstrip())
            if marker is None:
                continue
            line_start = self.source.rfind("\n", 0, comment.pos) + 1
            stands_alone = not self.source[line_start : comment.pos].strip()
            reason = marker["reason"].strip()
            line = self._line(comment.pos) + stands_alone
            stated = reason if re.search(r"\w", reason) else ""
            reasons[line] = reasons.get(line) or stated
        return reasons


def scan_source(source: str) -> Source:
    """Scan the text of one file.

    Args:
        source (str): The text of a Rust file.

    Returns:
        Source: The calls outside of test code and the files it loads.
    """
    rust = RustFile(source)
    return Source(rust.findings(), rust.declarations)


def _module_file(parent: Path, declaration: Declaration, files: dict[Path, Source]) -> Path | None:
    """Find the file that a ``mod name;`` in ``parent`` loads.

    A module file ``a.rs`` keeps its modules in ``a/``. A crate root, a ``mod.rs``
    and a file loaded through ``#[path]`` keep them next to themselves. The last
    kind cannot be told from the name, so both places are tried.

    Args:
        parent (Path): The file with the declaration.
        declaration (Declaration): The declaration.
        files (dict[Path, Source]): All files of the crates.

    Returns:
        Path | None: The file, or ``None`` when it is not among ``files``.
    """
    beside = parent.parent
    below = beside if parent.stem in {"lib", "main", "mod"} else beside / parent.stem
    bases = [base.joinpath(*declaration.parents) for base in (below, beside)]
    if declaration.path is not None:
        bases = bases if declaration.parents else [beside]
        candidates = [Path(base, declaration.path) for base in bases]
    else:
        names = (f"{declaration.name}.rs", f"{declaration.name}/mod.rs")
        candidates = [base / name for base in bases for name in names]
    resolved = (candidate.resolve() for candidate in candidates)
    return next((candidate for candidate in resolved if candidate in files), None)


def _test_only_files(files: dict[Path, Source]) -> set[Path]:
    """Return the files that only a test build loads.

    A file that nothing loads is a crate root or forgotten; it counts as normal
    code, and so does every file that normal code loads at least once.
    """
    loads = {
        path: [
            (target, declaration.is_test)
            for declaration in source.declarations
            if (target := _module_file(path, declaration, files)) is not None
        ]
        for path, source in files.items()
    }
    loaded = {target for targets in loads.values() for target, _ in targets}
    normal = files.keys() - loaded
    queue = list(normal)
    while queue:
        fresh = {target for target, is_test in loads[queue.pop()] if not is_test} - normal
        normal |= fresh
        queue.extend(fresh)
    test = {target for path in normal for target, _ in loads[path]} - normal
    queue = list(test)
    while queue:
        fresh = {target for target, _ in loads[queue.pop()]} - normal - test
        test |= fresh
        queue.extend(fresh)
    return test


def scan_repository(repo: Path) -> tuple[int, dict[Path, list[Finding]]]:
    """Scan all crates of a checkout.

    Args:
        repo (Path): The root of the checkout.

    Returns:
        tuple[int, dict[Path, list[Finding]]]: The number of files read, and the
            findings of each file that has any, by its path from ``repo``.
    """
    repo = repo.resolve()
    files = {
        path.resolve(): scan_source(path.read_text(encoding="utf-8"))
        for path in sorted(repo.glob("crates/*/src/**/*.rs"))
    }
    skipped = _test_only_files(files)
    findings = {
        path.relative_to(repo): source.findings
        for path, source in files.items()
        if source.findings and path not in skipped
    }
    return len(files), findings


def main(repo: Path = REPO) -> int:
    """Report every panicking call outside of tests.

    Args:
        repo (Path): The root of the checkout.

    Returns:
        int: 0 when there is none, 1 when there is one or no Rust file was found.
    """
    count, findings = scan_repository(repo)
    if count == 0:
        print(f"no-new-unwrap: no Rust file under {repo / 'crates'}", file=sys.stderr)
        return 1
    if findings:
        print("no-new-unwrap: FAILED\n", file=sys.stderr)
        for path, found in findings.items():
            for finding in found:
                print(f"{path.as_posix()}:{finding.line}", file=sys.stderr)
                print(f"    {finding.text}", file=sys.stderr)
                print(f"    {finding.advice}\n", file=sys.stderr)
        return 1
    print(f"no-new-unwrap: OK, {count} files checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
