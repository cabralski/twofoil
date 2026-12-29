"""Pure-Python DFA compiler for exact regex & motif constraints on traced sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from twofoil.ir import Expr, require, table


@dataclass(frozen=True)
class DFA:
    """Minimal deterministic finite automaton."""

    start: int
    accept: frozenset[int]
    transitions: dict[tuple[int, str], int]
    alphabet: frozenset[str]


# ---------------------------------------------------------------------------
# Recursive-descent regex parser -> Thompson NFA -> subset-construction DFA
# Supports: literals, '.', character classes '[ACGT]', '[^A]', grouping '(...)',
# alternation '|', '*', '+', '?'
# ---------------------------------------------------------------------------

class _RegexParser:
    def __init__(self, pattern: str, alphabet: Sequence[str]) -> None:
        self.pat = pattern
        self.pos = 0
        self.alphabet = tuple(alphabet)
        self.nfa_edges: dict[int, list[tuple[str | None, int]]] = {}
        self.next_state = 0

    def _new_state(self) -> int:
        s = self.next_state
        self.next_state += 1
        self.nfa_edges[s] = []
        return s

    def _edge(self, u: int, sym: str | None, v: int) -> None:
        self.nfa_edges[u].append((sym, v))

    def parse(self) -> tuple[int, int]:
        start, end = self._parse_alt()
        if self.pos != len(self.pat):
            raise ValueError(f"Unexpected character {self.pat[self.pos]!r} at index {self.pos}")
        return start, end

    def _parse_alt(self) -> tuple[int, int]:
        branches = [self._parse_concat()]
        while self.pos < len(self.pat) and self.pat[self.pos] == "|":
            self.pos += 1
            branches.append(self._parse_concat())
        if len(branches) == 1:
            return branches[0]
        s, e = self._new_state(), self._new_state()
        for bs, be in branches:
            self._edge(s, None, bs)
            self._edge(be, None, e)
        return s, e

    def _parse_concat(self) -> tuple[int, int]:
        parts: list[tuple[int, int]] = []
        while self.pos < len(self.pat) and self.pat[self.pos] not in "|)":
            parts.append(self._parse_quant())
        if not parts:
            s = self._new_state()
            return s, s
        s, cur_e = parts[0]
        for ps, pe in parts[1:]:
            self._edge(cur_e, None, ps)
            cur_e = pe
        return s, cur_e

    def _parse_quant(self) -> tuple[int, int]:
        atom = self._parse_atom()
        while self.pos < len(self.pat) and self.pat[self.pos] in "*+?":
            q = self.pat[self.pos]
            self.pos += 1
            a_s, a_e = atom
            s, e = self._new_state(), self._new_state()
            if q == "*":
                self._edge(s, None, a_s)
                self._edge(s, None, e)
                self._edge(a_e, None, a_s)
                self._edge(a_e, None, e)
            elif q == "+":
                self._edge(s, None, a_s)
                self._edge(a_e, None, a_s)
                self._edge(a_e, None, e)
            elif q == "?":
                self._edge(s, None, a_s)
                self._edge(s, None, e)
                self._edge(a_e, None, e)
            atom = (s, e)
        return atom

    def _parse_atom(self) -> tuple[int, int]:
        ch = self.pat[self.pos]
        if ch == "(":
            self.pos += 1
            inner = self._parse_alt()
            if self.pos >= len(self.pat) or self.pat[self.pos] != ")":
                raise ValueError("Unclosed '(' in regex pattern")
            self.pos += 1
            return inner
        if ch == "[":
            return self._parse_class()
        if ch == ".":
            self.pos += 1
            return self._symbol_set(self.alphabet)
        if ch == "\\":
            self.pos += 1
            if self.pos >= len(self.pat):
                raise ValueError("Dangling escape '\\' in regex pattern")
            lit = self.pat[self.pos]
            self.pos += 1
            return self._symbol_set((lit,))
        self.pos += 1
        return self._symbol_set((ch,))

    def _parse_class(self) -> tuple[int, int]:
        self.pos += 1  # skip '['
        neg = False
        if self.pos < len(self.pat) and self.pat[self.pos] == "^":
            neg = True
            self.pos += 1
        chars: set[str] = set()
        while self.pos < len(self.pat) and self.pat[self.pos] != "]":
            c = self.pat[self.pos]
            if self.pos + 2 < len(self.pat) and self.pat[self.pos + 1] == "-" and self.pat[self.pos + 2] != "]":
                end_c = self.pat[self.pos + 2]
                for code in range(ord(c), ord(end_c) + 1):
                    chars.add(chr(code))
                self.pos += 3
            else:
                chars.add(c)
                self.pos += 1
        if self.pos >= len(self.pat) or self.pat[self.pos] != "]":
            raise ValueError("Unclosed '[' in regex pattern")
        self.pos += 1
        if neg:
            chars = set(self.alphabet) - chars
        return self._symbol_set(sorted(chars))

    def _symbol_set(self, syms: Sequence[str]) -> tuple[int, int]:
        s, e = self._new_state(), self._new_state()
        for sym in syms:
            self._edge(s, sym, e)
        return s, e


def compile_dfa(pattern: str, alphabet: Sequence[str]) -> DFA:
    """Compile a regular expression over `alphabet` into a deterministic finite automaton."""
    alpha = tuple(dict.fromkeys(alphabet))
    parser = _RegexParser(pattern, alpha)
    nfa_start, nfa_accept = parser.parse()
    edges = parser.nfa_edges

    def eps_closure(states: frozenset[int]) -> frozenset[int]:
        stack = list(states)
        closure = set(states)
        while stack:
            u = stack.pop()
            for sym, v in edges[u]:
                if sym is None and v not in closure:
                    closure.add(v)
                    stack.append(v)
        return frozenset(closure)

    start_set = eps_closure(frozenset({nfa_start}))
    state_ids: dict[frozenset[int], int] = {start_set: 0}
    queue: list[frozenset[int]] = [start_set]
    dfa_trans: dict[tuple[int, str], int] = {}
    dfa_accept: set[int] = set()

    while queue:
        cur = queue.pop(0)
        cid = state_ids[cur]
        if nfa_accept in cur:
            dfa_accept.add(cid)
        for sym in alpha:
            nxt_raw: set[int] = set()
            for u in cur:
                for esym, v in edges[u]:
                    if esym == sym:
                        nxt_raw.add(v)
            if not nxt_raw:
                continue
            nxt = eps_closure(frozenset(nxt_raw))
            if nxt not in state_ids:
                state_ids[nxt] = len(state_ids)
                queue.append(nxt)
            dfa_trans[(cid, sym)] = state_ids[nxt]

    raw_dfa = DFA(
        start=0,
        accept=frozenset(dfa_accept),
        transitions=dfa_trans,
        alphabet=frozenset(alpha),
    )
    from twofoil.compress import minimize_dfa

    return minimize_dfa(raw_dfa)


def require_matches(seq: Sequence[Expr], pattern: str, alphabet: Sequence[str]) -> None:
    """Constrain `seq` (a list of character `Expr`s) to match `pattern` via a streaming DFA."""
    dfa = compile_dfa(pattern, alphabet)
    trans = dfa.transitions
    accept = dfa.accept

    num_states = len(set(trans.values()) | {dfa.start}) + 1
    st: Any = dfa.start
    for idx, ch in enumerate(seq):
        st = table(
            lambda s, c, t=trans: t.get((s, c), -1),
            st,
            ch,
            name=f"dfa_step_{idx}",
            domain_size=num_states,
        )
        require(st != -1)
    require(table(lambda s, acc=accept: s in acc, st, domain_size=2))


def require_forbid(seq: Sequence[Expr], motif: str) -> None:
    """Forbid contiguous substring `motif` anywhere in `seq` using a KMP prefix automaton."""
    if not motif:
        require(False)
        return
    m = len(motif)
    # Build KMP failure function
    lps = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and motif[k] != motif[i]:
            k = lps[k - 1]
        if motif[k] == motif[i]:
            k += 1
        lps[i] = k

    def kmp_step(matched: int, ch: str) -> int:
        j = matched
        while j > 0 and motif[j] != ch:
            j = lps[j - 1]
        if motif[j] == ch:
            j += 1
        return j

    st: Any = 0
    for idx, ch in enumerate(seq):
        st = table(kmp_step, st, ch, name=f"kmp_step_{idx}", domain_size=m + 1)
        require(st != m)


def require_forbid_any(seq: Sequence[Expr], motifs: Sequence[str], alphabet: Sequence[str]) -> None:
    """Forbid ANY substring in `motifs` simultaneously using a single Aho-Corasick DFA.

    Collapses k separate motif constraints into one compact automaton state on the
    frontier (dramatically reducing cut width compared to k separate KMP states).
    """
    clean_motifs = [m for m in motifs if m]
    if not clean_motifs:
        return
    alpha = tuple(dict.fromkeys(alphabet))

    # Build Aho-Corasick trie + failure links + complete transition table
    goto: list[dict[str, int]] = [{}]
    out_bad: list[bool] = [False]
    for motif in clean_motifs:
        cur = 0
        for ch in motif:
            nxt = goto[cur].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[cur][ch] = nxt
                goto.append({})
                out_bad.append(False)
            cur = nxt
        out_bad[cur] = True

    fail = [0] * len(goto)
    queue: list[int] = []
    for ch, nxt in goto[0].items():
        fail[nxt] = 0
        queue.append(nxt)

    while queue:
        r = queue.pop(0)
        for ch, u in goto[r].items():
            queue.append(u)
            f = fail[r]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[u] = goto[f].get(ch, 0)
            if out_bad[fail[u]]:
                out_bad[u] = True

    trans: dict[tuple[int, str], int] = {}
    for s in range(len(goto)):
        if out_bad[s]:
            continue
        for ch in alpha:
            cur = s
            while cur and ch not in goto[cur]:
                cur = fail[cur]
            nxt = goto[cur].get(ch, 0)
            trans[(s, ch)] = -1 if out_bad[nxt] else nxt

    from twofoil.compress import minimize_transition_table

    alive_states = {s for s in range(len(goto)) if not out_bad[s]}
    mini = minimize_transition_table(
        0,
        alpha,
        trans,
        accept=alive_states,
        dead_state=-1,
    )
    min_trans = mini.transitions
    num_states = mini.minimal_states + 1
    st: Any = mini.start
    for idx, ch in enumerate(seq):
        st = table(
            lambda s, c, t=min_trans: t.get((s, c), -1),
            st,
            ch,
            name=f"ac_step_{idx}",
            domain_size=num_states,
        )
        require(st != -1)
