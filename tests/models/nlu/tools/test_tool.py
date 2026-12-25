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

""" `Tool` (the `@tool` decorator, exposed signature, Python-stub rendering of `to_signature`, json
schema, injection, logs and errors), `Toolkit` (leaves, hooks dispatch), the annotation / signature
formatters. """

import typing
import datetime

import pytest

from models.nlu.tools import (
    Tool, ToolError, Toolkit, Translation, capture_logs, format_annotation, format_signature, tool
)


def state(subject,
          relation  : str,
          object,
          statement : str,
          *,

          evidence  : list,
          since     : typing.Optional[str] = None,
          volatility    : typing.Literal['stable', 'volatile'] = 'stable',
          salience  = 1,
          model     = None,
          ** _
         ):
    return statement

STATE_DOC   = Translation(en = 'Records a fact about `subject`', fr = 'Enregistre un fait sur `subject`')
state_tool  = Tool(state, description = STATE_DOC)

def _signature(function):
    import inspect
    return format_signature(inspect.signature(function))


# --- format_annotation -------------------------------------------------------------

@pytest.mark.parametrize('annotation, expected', [
    (typing.Literal['stable', 'volatile'], "Literal['stable', 'volatile']"),
    (typing.Optional[str],      'Optional[str]'),
    (typing.Union[str, None],   'Optional[str]'),
    (typing.Union[str, list],   'Union[str, list]'),
    (str | None,                'Optional[str]'),
    (int | str,                 'int | str'),
    (datetime.datetime,         'datetime'),
    (str,                       'str'),
    (typing.Any,                'Any'),
    (typing.List[int],          'List[int]'),
    (list[int],                 'list[int]'),
    (typing.Dict[str, typing.Any],  'Dict[str, Any]'),
    (typing.Callable[[int], str],   'Callable[[int], str]'),
    (typing.List,               'List'),
    (None,                      'None'),
    ('Fact',                    'Fact')
])
def test_format_annotation(annotation, expected):
    assert format_annotation(annotation) == expected


# --- format_signature --------------------------------------------------------------

def test_format_signature_markers_and_defaults():
    def f(a, b : int = 2, /, c = 'x', *, d, e : typing.Optional[str] = None): pass
    assert _signature(f) == "(a, b: int = 2, /, c='x', *, d, e: Optional[str] = None)"

    def g(* args, key = None, ** kwargs) -> typing.List[str]: pass
    assert _signature(g) == '(*args, key=None, **kwargs) -> List[str]'

    def h(): pass
    assert _signature(h) == '()'


# --- Tool --------------------------------------------------------------------------

def test_signature_excludes_injected_private_and_ignored_parameters():
    tool = Tool(state, description = STATE_DOC, ignore = ['salience'])

    assert list(tool.signature.parameters) == [
        'subject', 'relation', 'object', 'statement', 'evidence', 'since', 'volatility'
    ]
    assert tool.to_json()['function']['parameters']['required'] == [
        'subject', 'relation', 'object', 'statement', 'evidence'
    ]

def test_to_signature_renders_a_python_stub():
    tool = Tool(state, description = STATE_DOC)

    assert tool.to_signature() == (
        "def state(subject, relation: str, object, statement: str, *, evidence: list, "
        "since: Optional[str] = None, volatility: Literal['stable', 'volatile'] = 'stable', "
        "salience=1):\n"
        '    """Records a fact about `subject`"""'
    )

def test_to_signature_is_multilingual():
    tool = Tool(state, description = STATE_DOC)

    assert tool.to_signature(lang = 'fr').endswith('    """Enregistre un fait sur `subject`"""')
    # unknown language : english fallback
    assert tool.to_signature(lang = 'de').endswith('    """Records a fact about `subject`"""')

def test_to_signature_multiline_and_empty_descriptions():
    def search(query : str, k = 5):
        pass

    tool = Tool(search, description = 'Search `query`.\n\nReturn :\n    - the passages')
    assert tool.to_signature() == (
        'def search(query: str, k=5):\n'
        '    """\n'
        '    Search `query`.\n'
        '\n'
        '    Return :\n'
        '        - the passages\n'
        '    """'
    )

    # no docstring : a valid empty body
    assert Tool(search).to_signature() == 'def search(query: str, k=5):\n    ...'
    # triple quotes cannot close the docstring early
    tool = Tool(search, description = 'Use """ carefully')
    assert '"""Use \\"\\"\\" carefully"""' in tool.to_signature()

def test_to_signature_is_valid_python():
    import ast

    for lang in ('en', 'fr'):
        tree = ast.parse(state_tool.to_signature(lang = lang))
        assert isinstance(tree.body[0], ast.FunctionDef) and ast.get_docstring(tree.body[0])

def test_call_drops_unknown_kwargs():
    def add(a, b = 1):
        return a + b

    assert Tool(add, description = '')(1, b = 2, model = None) == 3

def test_tool_decorator_keeps_the_docstring():
    @tool(pure = True)
    def double(x: int):
        """ Doubles `x` """
        return 2 * x

    assert double.description == 'Doubles `x`' and double.pure and double(2) == 4

def test_tool_subclass_logs_and_errors():
    class Greet(Tool):
        name        = 'greet'
        description = Translation(en = 'Greets `name`', fr = 'Salue `name`')
        messages    = {
            'greeted'   : Translation(en = '{name} greeted', fr = '{name} salué'),
            'empty'     : Translation(en = 'no name', fr = 'pas de nom')
        }

        def call(self, name: str):
            if not name: raise self.error('empty')
            self.log('greeted', name = name)
            return len(name)

    greet = Greet()
    assert greet.to_signature('fr') == 'def greet(name: str):\n    """Salue `name`"""'
    with capture_logs() as logs:
        assert greet('Nausicaä') == 8
    assert [message['fr'] for message in logs] == ['Nausicaä salué']
    # outside a capture, a log is dropped
    assert greet('Nausicaä') == 8

    with pytest.raises(ToolError) as error:
        greet('')
    assert error.value.code == 'empty' and error.value.format('fr') == 'empty : pas de nom' and str(error.value) == 'empty : no name'
    assert greet.to_record()['messages']['greeted'] == {'en' : '{name} greeted', 'fr' : '{name} salué'}

def test_toolkit_leaves_and_hooks():
    def add(a: int, b: int = 1, *, toolkit):
        return (a + b, toolkit.name)

    inner   = Toolkit([add], name = 'inner', bindings = {'X' : 1}, profile = 'expressions', lead = 'go')
    outer   = Toolkit([inner, state_tool], name = 'outer', bindings = lambda: {'Y' : 2})

    assert [leaf.name for leaf in outer.leaves()] == ['add', 'state']
    # a tool of a toolkit receives the toolkit it belongs to (never re-bound by an outer one)
    assert next(outer.leaves())(1) == (2, 'inner')
    assert outer.bindings() == {'Y' : 2, 'X' : 1}
    assert outer.get_profile() == 'expressions' and Toolkit([add]).get_profile() == 'control'
    assert outer.get_lead() == 'go'
    assert [schema['function']['name'] for schema in outer.to_json()] == ['add', 'state']

    with pytest.raises(ValueError):
        Toolkit([inner, Toolkit([], lead = 'other')]).get_lead()
    with pytest.raises(ValueError):
        Toolkit([inner, Toolkit([], bindings = {'X' : 3})]).bindings()
    with pytest.raises(TypeError):
        outer()

def test_toolkit_refuses_two_leaves_of_the_same_name():
    def add(a: int):
        return a

    with pytest.raises(ValueError, match = 'Duplicated'):
        Toolkit([add, Toolkit([Tool(add)])])

def test_toolkit_owns_its_protocol_with_its_own_format_or_continuation():
    assert not Toolkit([]).owns_protocol() and not Toolkit([], lead = 'go').owns_protocol()
    assert Toolkit([], tools_format = '{{ python_signatures }}').owns_protocol()
    assert Toolkit([Toolkit([], continue_truncated = True)]).owns_protocol()

def test_toolkit_finalize_dispatches_in_order():
    seen = []
    class Hook(Tool):
        def __init__(self, name):
            super().__init__(lambda: None, name = name)
        def finalize(self, tool_round):
            seen.append(self.name)

    Toolkit([Hook('a'), Toolkit([Hook('b')]), Hook('c')]).finalize(None)
    assert seen == ['a', 'b', 'c']


# --- native schema (`to_json`), argument conversion, injection ---------------------

from models.nlu.tools import json_schema, coerce_argument

_EMPTY  = __import__('inspect').Parameter.empty


@pytest.mark.parametrize('annotation, expected', [
    (str,                   {'type' : 'string'}),
    (int,                   {'type' : 'integer'}),
    (float,                 {'type' : 'number'}),
    (bool,                  {'type' : 'boolean'}),
    (list,                  {'type' : 'array'}),
    (dict,                  {'type' : 'object'}),
    (typing.List[str],      {'type' : 'array', 'items' : {'type' : 'string'}}),
    (list[int],             {'type' : 'array', 'items' : {'type' : 'integer'}}),
    (typing.Dict[str, int], {'type' : 'object'}),
    (typing.Optional[int],  {'type' : 'integer'}),
    (int | None,            {'type' : 'integer'}),
    (typing.Union[int, str],    {'type' : ['integer', 'string']}),
    (typing.Literal['a', 'b'],  {'type' : 'string', 'enum' : ['a', 'b']}),
    (datetime.datetime,     {'type' : 'string'}),
    (typing.Any,            {}),
    ('Fact',                {'type' : 'string'})
])
def test_json_schema(annotation, expected):
    assert json_schema(annotation) == expected

def test_to_json_is_a_function_schema():
    tool = Tool(
        state, description = STATE_DOC, ignore = ['salience', 'since'],
        parameters = {'subject' : {'en' : 'the subject', 'fr' : 'le sujet'}}
    )
    schema = tool.to_json('fr')

    assert schema['type'] == 'function'
    assert schema['function']['name'] == 'state'
    assert schema['function']['description'] == 'Enregistre un fait sur `subject`'
    assert schema['function']['parameters'] == {
        'type'  : 'object',
        'properties'    : {
            'subject'   : {'type' : 'string', 'description' : 'le sujet'},
            'relation'  : {'type' : 'string'},
            'object'    : {'type' : 'string'},
            'statement' : {'type' : 'string'},
            'evidence'  : {'type' : 'array'},
            'volatility'    : {'type' : 'string', 'enum' : ['stable', 'volatile']}
        },
        'required'  : ['subject', 'relation', 'object', 'statement', 'evidence']
    }

@pytest.mark.parametrize('value, annotation, expected', [
    ('42',      str,    '42'),
    ('42',      int,    42),
    ('4.5',     float,  4.5),
    ('true',    bool,   True),
    ('["a"]',   list,   ['a']),
    ('{"a": 1}',    dict,   {'a' : 1}),
    ('not json',    int,    'not json'),
    ('42',      _EMPTY, 42),
    ('hello',   _EMPTY, 'hello'),
    ('[1, 2]',  typing.Any, [1, 2]),
    (3,         str,    3)
])
def test_coerce_argument(value, annotation, expected):
    assert coerce_argument(value, annotation) == expected

def test_bind_injects_the_model_without_exposing_it():
    def ask(question : str, *, model, ** _):
        return (question, model)

    tool  = Tool(ask)
    bound = tool.bind(model = 'the-model', other = 1)

    assert bound is not tool and bound('q') == ('q', 'the-model')
    assert list(bound.signature.parameters) == ['question'] == list(tool.signature.parameters)
    assert bound.to_json() == tool.to_json()

def test_bind_is_a_noop_without_injected_parameter():
    def plain(x : int):
        return x
    tool = Tool(plain)
    assert tool.bind(model = 'm') is tool
