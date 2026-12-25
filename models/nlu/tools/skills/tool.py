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
    `SkillTool` : a skill offered to the model — a tool **versioned** by the content of its folder, run by the runner in
    a process of its own (`execution.py`), **deferred** while a memory presents the skills (`Tool.deferred` : never
    declared in the prompt, its prefix stays the same whatever the skills, see `library.SkillOffer`).

    Its signature is rebuilt from the description of its function by the runner (the JSON schema of each parameter back
    to a Python annotation : `annotation_of`) : the native arguments are converted and bound like those of any tool, and
    a call that does not match it is refused with the signature and the descriptions of its parameters
    (`binding_error`) — the model corrects its call at the next pass. Its result is the JSON value of the function.

    **Dates** (see `dates.py`) : a day or a period of the skill is written by the model as it speaks (« samedi », « ce
    week-end », or ISO with `soft_dates = False`), read from the day of the turn (`set_clock(now, tz)`, the calendar of
    the agent) and given to the runner as ISO days ; a value it cannot read is refused with the forms it accepts. The
    parameter `today` of the skill (`injected` by the runner) is the day of the turn, never shown to the model.
    Each call is recorded with the arguments the model wrote and, when they differ, those the skill received
    (`resolved`).

    **Its view** : where the caller shows it (`display_lang`), the function `display` of the skill gives the view of its
    result, checked (`View.from_dict`, never a file) then shown (`Tool.show`). A view that fails changes nothing to the
    result : it is recorded (`display_error`), and told to the agent trying the skill in its workshop.
"""

import time
import typing
import inspect
import logging

from utils.translation import Translation
from ..schema import format_signature
from ..tool import Tool
from ..views import View
from ... import dates as calendar
from .dates import DATE_FORMAT, HINTS, PERIOD_FORMAT, TODAY, DateError, SoftDate, SoftPeriod, date_format, resolve

logger = logging.getLogger(__name__)

_TYPES  = {'string' : str, 'integer' : int, 'number' : float, 'boolean' : bool, 'null' : type(None)}

class SkillTool(Tool):
    """
        Arguments :
            - entry     : its `SkillEntry` (see `catalog.py`), usable
            - runner    : the `SkillRunner` running it
            - on_call   : called after each call with its record (`{name, version, beta, arguments, duration, error}`, the
              long texts of its arguments shortened)
            - aliases   : the other names a call may give it (see `Tool.aliases`)
            - soft_dates    : whether its days and periods may be written as spoken (`False` : ISO days only)
            - deferred  : whether it is deferred (see `Tool.deferred`), `False` : declared in the prompt
            - display_lang  : the language of its view (`None` : no view is asked)
    """
    deferred    = True
    messages    = {
        'invalid_arguments' : Translation(
            fr = 'Arguments invalides ({error}). Appelle-la ainsi : {call}{parameters}',
            en = 'Invalid arguments ({error}). Call it as: {call}{parameters}'
        ),
        'failed'    : Translation(
            fr = 'La compétence {name} a échoué : {error}', en = 'The skill {name} failed: {error}'
        ),
        'timeout'   : Translation(
            fr = "La compétence {name} n'a pas répondu à temps ({seconds} s).",
            en = 'The skill {name} did not answer in time ({seconds} s).'
        ),
        'unavailable'   : Translation(
            fr = 'La compétence {name} ne peut pas être lancée : {error}', en = 'The skill {name} cannot be run: {error}'
        ),
        'invalid_display'   : Translation(
            fr = "Le résultat est bon, mais sa vue n'a pas pu être affichée : {error}",
            en = 'The result is fine, but its view could not be shown: {error}'
        ),
        'invalid_date'  : Translation(
            fr = "« {value} » n'est pas une date lisible pour {param}. Écris {hint}.",
            en = '"{value}" is not a readable date for {param}. Write {hint}.'
        ),
        'not_a_day'     : Translation(
            fr = "« {value} » désigne plusieurs jours, et {param} est un seul jour. Écris {hint}.",
            en = '"{value}" covers several days, and {param} is a single day. Write {hint}.'
        )
    }

    def __init__(self, entry, runner, *, on_call = None, aliases = (), soft_dates = True, deferred = True,
                 display_lang = None):
        self.entry      = entry
        self.runner     = runner
        self.on_call    = on_call
        self.soft_dates = soft_dates
        self.display_lang   = display_lang
        self.now, self.tz   = None, None
        manifest = entry.manifest
        super().__init__(
            name    = entry.name,
            description = Translation(fr = manifest.get_description('fr'), en = manifest.get_description('en')),
            parameters  = {
                param['name'] : self._parameter_text(param) for param in self.exposed_parameters
                if param.get('description') or date_format(param.get('schema', None)) is not None
            },
            version = entry.version,
            aliases = aliases,
            deferred    = deferred
        )
        # the exposed signature : the one of the function of the skill (`call` takes them as keywords)
        self.__dict__['signature'] = signature_of(entry.description)

    def __call__(self, * args, ** kwargs):
        bound = self.signature.bind(* args, ** kwargs)
        return self.call(** bound.arguments)

    @property
    def beta(self):
        return self.entry.beta

    @property
    def exposed_parameters(self):
        """ The described parameters of the skill the model gives (see `exposed_parameters`) """
        return exposed_parameters(self.entry.description)

    def set_clock(self, now, tz = None):
        """ The time of the turn (a timestamp) and the calendar of the agent : what the dates are read from """
        self.now, self.tz = now, tz

    def call(self, ** arguments):
        given    = dict(arguments)
        resolved = self._resolve_dates(arguments)
        manifest = self.entry.manifest
        result   = self.runner.call(
            self.entry.folder, manifest.entry, resolved, secrets = manifest.secrets, lang = self.display_lang,
            display = manifest.display if self.display_lang is not None else None
        )
        error    = result.error
        failure  = self._show(result.output) if error is None else None
        self._record(given, result.duration, error, resolved = resolved, display_error = failure)
        if error is None: return result.output.get('result', None)

        kind, text = error.get('type', None), ' '.join(str(error.get('message', '') or '').split())
        if kind == 'arguments': raise self.binding_error(TypeError(text))
        if kind == 'timeout':   raise self.error('timeout', name = self.name, seconds = self.runner.timeout)
        if kind in ('value', 'exception'): raise self.error('failed', name = self.name, error = text)
        raise self.error('unavailable', name = self.name, error = text or kind)

    def _show(self, output):
        """ Shows the view of the `output` of the runner : why it could not be (`None` : shown, or no view) — told to the
            agent in the workshop of the skill """
        error, view = output.get('display_error', None), output.get('display', None)
        if error is None and view is not None:
            try:
                self.show(View.from_dict(view))
            except ValueError as e:
                error = str(e)
        if error is None: return None
        logger.warning('[skills] The view of {} is not shown : {}'.format(self.name, error))
        if self.beta: self.log('invalid_display', error = _short(error))
        return error

    def binding_error(self, error):
        """ The `ToolError` of a call that does not match the signature : the signature and the descriptions of the
            parameters """
        details = ''.join(
            '\n- {} : {}'.format(param['name'], param['description'])
            for param in self.exposed_parameters if param.get('description')
        )
        return self.error('invalid_arguments', error = str(error), call = self.call_text(), parameters = details)

    def call_text(self):
        """ The call of the skill as the model writes it (see `call_text`) """
        return call_text(self.entry)

    def _resolve_dates(self, arguments):
        """ `arguments` with their days and periods as the runner reads them (ISO), and the day of the turn (`today`)
            when the skill takes it — a `ToolError` for a date that cannot be read """
        now   = self.now if self.now is not None else time.time()
        kinds = {param['name'] : date_format(param.get('schema', None)) for param in self.exposed_parameters}
        out   = dict(arguments)
        for name, value in arguments.items():
            kind = kinds.get(name, None)
            if kind is None or value is None: continue
            try:
                out[name] = resolve(value, kind, now = now, tz = self.tz, soft = self.soft_dates)
            except DateError as e:
                hint = HINTS[(kind if e.code == 'invalid' else DATE_FORMAT, self.soft_dates)]
                self._record(arguments, 0., {'type' : 'date'})
                raise self.error(
                    'invalid_date' if e.code == 'invalid' else 'not_a_day', value = e.value, param = name, hint = hint
                ) from None
        if len(self.exposed_parameters) < len(self.entry.description['parameters']):
            out[TODAY] = calendar.to_datetime(now, self.tz).date().isoformat()
        return out

    def _parameter_text(self, param):
        """ The description of a parameter, with the forms of a date when it is one """
        description, kind = param.get('description', None), date_format(param.get('schema', None))
        if kind is None: return description
        hint = HINTS[(kind, self.soft_dates)]
        if not description: return hint
        return Translation(** {lang : '{} — {}'.format(description, hint.get(lang)) for lang in ('fr', 'en')})

    def _record(self, arguments, duration, error, *, resolved = None, display_error = None):
        if self.on_call is None: return
        try:
            record = {
                'name' : self.name, 'version' : self.version, 'beta' : self.beta,
                'arguments' : {key : _short(value) for key, value in arguments.items()}, 'duration' : round(duration, 3),
                'error' : (error or {}).get('type', None)
            }
            if display_error is not None: record['display_error'] = _short(display_error)
            if resolved is not None and resolved != arguments:
                # the days as the skill received them (ISO, a period as a list), the other values shortened
                record['resolved'] = {
                    key : list(value) if isinstance(value, (list, tuple)) else _short(value) for key, value in resolved.items()
                }
            self.on_call(record)
        except Exception:
            logger.warning('[skills] The record of a call failed', exc_info = True)

def _short(value, max_length = 200):
    """ `value` as recorded : a JSON scalar as is, a long text shortened, anything else as its shortened `repr` """
    if value is None or isinstance(value, (bool, int, float)): return value
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= max_length else text[: max_length] + '…'

def date_kinds(entry):
    """ The types of the dates (`date` / `period`) the parameters of the usable skill `entry` take, in order (`[]` : none) """
    kinds = [date_format(param.get('schema', None)) for param in exposed_parameters(entry.description)]
    return [kind for kind in (DATE_FORMAT, PERIOD_FORMAT) if kind in kinds]

def call_text(entry):
    """ The call of the usable skill `entry` as the model writes it : `get_weather(place: str, days: int = 1)` """
    return '{}{}'.format(entry.name, format_signature(signature_of(entry.description)))

def signature_of(description):
    """ The `inspect.Signature` of a function described by the runner (`{parameters : [{name, schema, required,
        default}]}`), the parameters it fills itself (`injected`) left out """
    return inspect.Signature([
        inspect.Parameter(
            param['name'], inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation = annotation_of(param.get('schema', None)),
            default = inspect.Parameter.empty if param.get('required', False) else param.get('default', None)
        ) for param in exposed_parameters(description)
    ])

def exposed_parameters(description):
    """ The parameters of a function described by the runner the model gives : those it fills itself (`injected` :
        `today`) left out """
    return [param for param in description.get('parameters', ()) if not param.get('injected', False)]

def annotation_of(schema):
    """ The Python annotation of a JSON schema (the inverse of `runner.json_schema`) : `typing.Any` when unknown """
    if not isinstance(schema, dict) or not schema: return typing.Any
    if 'anyOf' in schema:
        values = [item for item in schema['anyOf'] if item != {'type' : 'null'}]
        if len(values) == 1 and len(values) < len(schema['anyOf']): return typing.Optional[annotation_of(values[0])]
        return typing.Any
    if 'enum' in schema and schema['enum']:
        return typing.Literal.__getitem__(tuple(schema['enum']))
    if schema.get('format', None) == DATE_FORMAT:   return SoftDate
    if schema.get('format', None) == PERIOD_FORMAT: return SoftPeriod
    kind = schema.get('type', None)
    if kind == 'array':
        return list[annotation_of(schema['items'])] if 'items' in schema else list
    if kind == 'object':
        return dict[str, annotation_of(schema['additionalProperties'])] if 'additionalProperties' in schema else dict
    return _TYPES.get(kind, typing.Any)
