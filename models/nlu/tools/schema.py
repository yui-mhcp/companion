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
    The **schemas** of the tools : how a Python signature is shown to a model, in the two formats
    of the tool-calling loop (`tool_calls.py`) :
        - `format_annotation` / `format_signature`  : the compact Python rendering of a signature
          (the stubs of the `python` mode, `Tool.to_signature`)
        - `json_schema`     : the JSON schema of an annotation (the function schemas of the
          `native` mode, `Tool.to_json`)
        - `coerce_argument` : the conversion of the text of a native argument to its annotated type
"""

import json
import types
import typing
import inspect
import datetime

def format_annotation(annotation):
    """
        Compact Python rendering of a type annotation, as a model reads it in a signature

        Example :
        ```python
        format_annotation(typing.Literal['stable', 'volatile'])   # "Literal['stable', 'volatile']"
        format_annotation(typing.Optional[str])     # 'Optional[str]'
        format_annotation(datetime.datetime)        # 'datetime'
        format_annotation(typing.Dict[str, typing.Any]) # 'Dict[str, Any]'
        ```
    """
    if annotation is inspect.Parameter.empty: return ''
    elif isinstance(annotation, str): return annotation
    elif annotation is None or annotation is type(None): return 'None'
    elif annotation is Ellipsis: return '...'
    elif isinstance(annotation, (list, tuple)):
        # the arguments of a `Callable[[...], ...]`
        return '[{}]'.format(', '.join(format_annotation(arg) for arg in annotation))

    origin  = typing.get_origin(annotation)
    args    = typing.get_args(annotation)
    if origin is typing.Literal:
        return 'Literal[{}]'.format(', '.join(repr(arg) for arg in args))
    elif origin is typing.Annotated:
        return format_annotation(args[0])
    elif origin is typing.Union or origin is types.UnionType:
        if len(args) == 2 and type(None) in args:
            return 'Optional[{}]'.format(format_annotation(args[0] if args[1] is type(None) else args[1]))
        elif origin is types.UnionType:
            return ' | '.join(format_annotation(arg) for arg in args)
        return 'Union[{}]'.format(', '.join(format_annotation(arg) for arg in args))
    elif origin is not None:
        # `typing.List[int]` (`_name = 'List'`) or `list[int]` (the name of the origin)
        name = getattr(annotation, '_name', None) or getattr(origin, '__name__', None) or repr(origin)
        if not args: return name
        return '{}[{}]'.format(name, ', '.join(format_annotation(arg) for arg in args))
    elif annotation is typing.Any:
        return 'Any'
    elif isinstance(annotation, typing.TypeVar):
        return annotation.__name__
    elif isinstance(annotation, type):
        return annotation.__name__
    return repr(annotation).replace('typing.', '')

def format_signature(signature):
    """
        Renders an `inspect.Signature` like `str(signature)` (same `/` and `*` markers, defaults
        rendered with `repr`), but with the compact annotations of `format_annotation`

        Example : `(subject, relation: str, *, evidence: list, volatility: Literal['stable', 'volatile'] = 'stable') -> str`
    """
    params  = list(signature.parameters.values())
    parts   = []
    kw_only_marker  = True
    for i, param in enumerate(params):
        if param.kind == param.VAR_POSITIONAL:
            kw_only_marker = False
        elif param.kind == param.KEYWORD_ONLY and kw_only_marker:
            parts.append('*')
            kw_only_marker = False

        text = param.name
        if param.kind == param.VAR_POSITIONAL:  text = '*' + text
        elif param.kind == param.VAR_KEYWORD:   text = '**' + text

        annotation = format_annotation(param.annotation)
        if annotation: text += ': ' + annotation
        if param.default is not param.empty:
            text += '{}{}'.format(' = ' if annotation else '=', repr(param.default))
        parts.append(text)

        if param.kind == param.POSITIONAL_ONLY and (
            i + 1 == len(params) or params[i + 1].kind != param.POSITIONAL_ONLY
        ):
            parts.append('/')

    text = '({})'.format(', '.join(parts))
    if signature.return_annotation is not signature.empty:
        text += ' -> {}'.format(format_annotation(signature.return_annotation))
    return text

_JSON_TYPES = {
    str     : 'string',
    int     : 'integer',
    float   : 'number',
    bool    : 'boolean',
    list    : 'array',
    tuple   : 'array',
    set     : 'array',
    dict    : 'object',
    datetime.date       : 'string',
    datetime.datetime   : 'string'
}

def json_schema(annotation):
    """
        The JSON schema of a type annotation (the `parameters` of a function schema, as the chat
        templates render them) : the builtin types, `List[...]` (`items`), `Literal` (`enum`),
        `Optional[...]` (the schema of the type), `Union` (a list of types). An unknown or missing
        annotation is a `string` (the format the models are trained on always has a `type`), and
        `Any` has no constraint

        Example :
        ```python
        json_schema(typing.List[str])   # {'type' : 'array', 'items' : {'type' : 'string'}}
        json_schema(typing.Literal['a', 'b'])   # {'type' : 'string', 'enum' : ['a', 'b']}
        ```
    """
    if annotation is inspect.Parameter.empty or isinstance(annotation, str):
        return {'type' : 'string'}
    elif annotation is typing.Any:
        return {}
    elif annotation is None or annotation is type(None):
        return {'type' : 'null'}

    origin  = typing.get_origin(annotation)
    args    = typing.get_args(annotation)
    if origin is typing.Literal:
        types_ = {_JSON_TYPES.get(type(arg), 'string') for arg in args}
        schema = {'type' : types_.pop()} if len(types_) == 1 else {}
        schema['enum'] = list(args)
        return schema
    elif origin is typing.Annotated:
        return json_schema(args[0])
    elif origin is typing.Union or origin is types.UnionType:
        args = [arg for arg in args if arg is not type(None)]
        if len(args) == 1: return json_schema(args[0])
        schemas = [json_schema(arg) for arg in args]
        if all(list(schema) == ['type'] for schema in schemas):
            return {'type' : list(dict.fromkeys(schema['type'] for schema in schemas))}
        return {'anyOf' : schemas}
    elif origin is not None:
        schema = {'type' : _JSON_TYPES.get(origin, 'string')}
        if schema['type'] == 'array' and args and args[0] is not Ellipsis:
            schema['items'] = json_schema(args[0])
        return schema
    return {'type' : _JSON_TYPES.get(annotation, 'string')}

def coerce_argument(value, annotation):
    """
        Converts the **text** of a native tool-call argument (the XML parameters of Qwen3.x carry
        every value as raw text, the non-string ones being JSON) to its annotated type : a
        `string` stays as is (`"42"` is a valid name), a typed one is read as JSON (an invalid one
        is returned unchanged : the binding / the tool reports it), an unannotated one is read
        as JSON only when it looks like JSON
    """
    if not isinstance(value, str): return value

    schema  = json_schema(annotation)
    kind    = schema.get('type', None)
    if kind == 'string' and annotation is not inspect.Parameter.empty:
        return value

    text = value.strip()
    if kind == 'string' or kind is None:
        # unannotated (`string` by default) or `Any` : only an obvious JSON value is converted
        if not (text[:1] in '[{' or text in ('null', 'true', 'false') or _is_number(text)):
            return value
    try:
        return json.loads(text)
    except ValueError:
        return value

def _is_number(text):
    try:
        float(text)
        return bool(text)
    except ValueError:
        return False
