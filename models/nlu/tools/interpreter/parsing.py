# Copyright (C) 2025-now yui-mhcp project author. All rights reserved.
# Licenced under the Affero GPL v3 Licence (the "Licence").
# you may not use this file except in compliance with the License.
# See the "LICENCE" file at the root of the directory for the licence information.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
    The top-level statements of a program (`_parse_statements`).

    Recovery : when the whole code does not parse, it is split into statement chunks (`tokenize`
    groups the lines while brackets are open or a line continues ; an unclosed bracket ends at
    the next line starting at column 0 ; the indented body of a block follows its header) and
    each chunk is parsed alone : a broken chunk is one `SyntaxError` statement, the others run
    normally. Comments and blank lines never get an index.

    Repair : a chunk that does not parse is parsed again with its **inner quotes** escaped
    (`repair_quotes` : `new="Dit "bonjour"."` -> `new="Dit \"bonjour\"."`, the most frequent error of
    a model writing text in a string) — kept only if it parses, the chunk being a `SyntaxError`
    statement otherwise. A code that parses is never repaired.
"""

import io
import ast
import tokenize

from .errors import format_error

_OPENING    = frozenset('([{')
_CLOSING    = frozenset(')]}')
# the clauses continuing a block at the indentation of its header
_CLAUSES    = frozenset({'elif', 'else', 'except', 'finally', 'case'})
# the quotes of a string literal, and what may follow the quote closing one (spaces skipped)
_QUOTES     = frozenset('"\'')
_AFTER_STRING   = frozenset(',)]}\n')

def _target_of(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None

def _source_of(code, node):
    return ast.get_source_segment(code, node) or ''

def _parse_statements(code):
    """ `[(node, source, lineno, error)]` : the top-level statements in program order """
    try:
        tree = ast.parse(code)
    except Exception:
        return _recover_statements(code)
    return [(node, _source_of(code, node), node.lineno, None) for node in tree.body]

def split_incomplete_tail(code):
    """
        `(complete, tail)` : `code` without its **last** statement when that one does not parse (a
        program cut in the middle of it, e.g. by a generation budget) — the lines before it,
        comments included, and its source (`None` : nothing dropped, `code` is returned as is). An
        earlier broken statement is kept (it is an error of the program, reported by `run`)
    """
    if not code or not code.strip(): return code, None
    try:
        ast.parse(code)
        return code, None
    except Exception:
        pass

    statements = _recover_statements(code)
    if not statements or statements[-1][3] is None: return code, None
    lines = io.StringIO(code).readlines()
    start = statements[-1][2]
    return ''.join(lines[: start - 1]).rstrip(), ''.join(lines[start - 1 :]).strip()

def _recover_statements(code):
    """ Parses the statement chunks of an unparsable `code` one by one (see `_split_chunks`) """
    lines   = io.StringIO(code).readlines()
    statements  = []
    for start, end in _split_chunks(lines):
        source = ''.join(lines[start - 1 : end])
        try:
            tree, source = _parse_chunk(source)
        except Exception as e:
            statements.append((None, source.strip(), start, format_error(e)))
            continue

        sources = [ast.get_source_segment(source, node) or '' for node in tree.body]
        ast.increment_lineno(tree, start - 1)
        statements.extend((node, text, node.lineno, None) for node, text in zip(tree.body, sources))
    return statements

def _parse_chunk(source):
    """ `(tree, source)` of a statement chunk — repaired by `repair_quotes` if it does not parse as is
        (the error of the original chunk is raised when the repair does not parse either) """
    try:
        return ast.parse(source), source
    except Exception as error:
        repaired = repair_quotes(source)
        if repaired != source:
            try:
                return ast.parse(repaired), repaired
            except Exception:
                pass
        raise error

def repair_quotes(source):
    """
        `source` with the inner quotes of its one-line string literals escaped : inside a string
        opened by `"` (or `'`), a `"` closes it only when followed (spaces skipped) by `,` `)` `]` `}`
        or the end of the line — any other one is escaped (`à "entendre" la` -> `à \"entendre\" la`,
        `l'idée` in a `'...'` string -> `l\'idée`). Triple-quoted strings, escapes and comments are
        copied as is. A heuristic : its result is only used if it parses
    """
    out, i, n = [], 0, len(source)
    while i < n:
        char = source[i]
        if char == '#':
            end = source.find('\n', i)
            end = n if end == -1 else end
            out.append(source[i : end])
            i = end
        elif char in _QUOTES and source.startswith(char * 3, i):
            end = _triple_end(source, i + 3, char * 3)
            out.append(source[i : end])
            i = end
        elif char in _QUOTES:
            out.append(char)
            i += 1
            while i < n and source[i] != '\n':
                current = source[i]
                if current == '\\':
                    out.append(source[i : i + 2])
                    i += 2
                    continue
                if current == char:
                    rest = source[i + 1 :].lstrip(' \t')
                    if not rest or rest[0] in _AFTER_STRING:
                        out.append(char)
                        i += 1
                        break
                    out.append('\\' + char)
                else:
                    out.append(current)
                i += 1
        else:
            out.append(char)
            i += 1
    return ''.join(out)

def _triple_end(source, start, quotes):
    """ The index right after the triple quotes `quotes` closing a string opened before `start`
        (the end of `source` if unclosed) """
    i = start
    while i < len(source):
        if source[i] == '\\':
            i += 2
        elif source.startswith(quotes, i):
            return i + 3
        else:
            i += 1
    return len(source)

def _split_chunks(lines):
    """
        `[(first, last)]` line ranges (1-based, inclusive) of the statement chunks : the logical
        lines, the indented body (and the `else` / `elif` ... clauses) of a block being merged
        into its header
    """
    chunks  = []
    block   = False
    for first, last, column, head, colon in _logical_lines(lines):
        if chunks and block and (column > 0 or head in _CLAUSES):
            chunks[-1][1] = last
        else:
            chunks.append([first, last])
            block = colon
    return [tuple(chunk) for chunk in chunks]

def _logical_lines(lines):
    """
        `[first, last, column, head, colon]` of each logical line holding code : its line range,
        the column and text of its first token, whether it ends with `:` (a block header).

        `tokenize` gives the tokens (strings, comments and line continuations handled) ; the
        brackets are counted here, so that an unclosed bracket ends at the next line starting at
        column 0 (but a closing bracket). On a tokenization error (e.g. an unterminated string),
        the current line ends at the error and the tokenization restarts on the next line.
    """
    logical = []
    start   = 1
    while start <= len(lines):
        offset  = start - 1
        current = None
        depth   = 0
        readline    = io.StringIO(''.join(lines[offset:])).readline
        try:
            for token in tokenize.generate_tokens(readline):
                row = token.start[0] + offset
                if token.type in (tokenize.NEWLINE, tokenize.NL):
                    if current is not None and depth == 0:
                        logical.append(current)
                        current = None
                    continue
                elif token.type == tokenize.COMMENT:
                    if current is not None: current[1] = max(current[1], row)
                    continue
                elif token.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
                    continue

                if (
                    current is not None and depth > 0 and row > current[1]
                    and token.start[1] == 0 and token.string not in _CLOSING
                ):
                    # an unclosed bracket : a new statement starts at column 0
                    logical.append(current)
                    current, depth = None, 0

                if current is None:
                    current = [row, row, token.start[1], token.string, False]
                current[1] = max(current[1], token.end[0] + offset)
                current[4] = token.type == tokenize.OP and token.string == ':'
                if token.type == tokenize.OP:
                    if token.string in _OPENING:    depth += 1
                    elif token.string in _CLOSING:  depth = max(0, depth - 1)
        except (tokenize.TokenError, SyntaxError) as e:
            if isinstance(e, SyntaxError):
                lineno = e.lineno or 1
            else:
                lineno = e.args[1][0] if len(e.args) > 1 and e.args[1] else 1
            row = min(max(offset + lineno, start), len(lines))
            if current is not None:
                row = max(row, current[1])
                current[1], current[4] = row, False
                logical.append(current)
            else:
                # the error line itself (if not already covered, e.g. by an error at the end)
                text = lines[row - 1]
                covered = logical[-1][1] if logical else 0
                if row > covered and text.strip() and not text.strip().startswith('#'):
                    logical.append([row, row, len(text) - len(text.lstrip()), text.split()[0], False])
            start = row + 1
            continue

        if current is not None: logical.append(current)
        break
    return logical
