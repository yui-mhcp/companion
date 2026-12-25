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
    `CardTool` : the base of the tools of the card writer — a `Tool` of the `CardToolkit` (its
    `toolkit` : the working copy, the turns, the operations), carrying everything about one
    operation in one place :
        - `name` / `description` / `messages`   : what the model reads (the stub, the summaries and
          the errors, `Translation`s) ; `order` : its rank in the prompt
        - `call(...)`   : the tool the model calls — its signature is the stub. It validates the call
          (`operation`), applies it to the working copy (`toolkit.apply`) and `log`s its summary
        - `card_of(op)` : the card an operation writes (`op.data['name']`, the agenda for its tools)
        - `apply(state, op, ...)` (static, pure) : the **semantics** of an accepted `Operation` on a
          `CardState`, from its normalized `data` only — run on the working copy during the review
          loop, then on the current state of the store at the commit (`CardStore.commit`, a decision
          journaled before a restart being committed again from its record)

    The shared pipeline (`operation`) : the call is recorded as an `Operation` — its arguments
    captured from the call, the target and `evidence` excepted —, a call identical to an accepted
    one is a `duplicate`, then its `evidence` is checked, then the block of the tool (its own checks,
    filling `op.data`) ; a `CardError` raised anywhere rejects the operation (recorded with its
    error) and is the error of the statement.

    ```python
    class Forget(CardTool):
        name        = 'forget'
        order       = 50
        target      = 'name'
        description = Translation(fr = 'Oublie la fiche `name`.', en = 'Forgets the card `name`.')
        messages    = {'forgotten' : Translation(fr = '{name} : oubliée', en = '{name}: forgotten')}

        def call(self, name: str, *, evidence: list):
            with self.operation(name) as op:
                op.data = {'name' : name}
            self.toolkit.apply(op)
            self.log('forgotten', name = name)

        @staticmethod
        def apply(state, op, *, t, source, base = None, ids = None):
            ...
    ```
"""

import inspect

from contextlib import contextmanager

from utils.translation import get_translation
from ....tools import Tool
from ..card import CardError

class CardTool(Tool):
    """ A tool of the card writer (see the module docstring) : `toolkit` is its `CardToolkit` """
    # its rank in the prompt (the stubs are rendered in this order)
    order   = 100
    # the parameter naming the target of the operation (never recorded in its `args`)
    target  = None
    # whether the tool is offered to a writing pass by default (`False` : only by its name, e.g. an operation of
    # another task committed by the store)
    offered = True

    def __init__(self, toolkit = None):
        super().__init__()
        self.toolkit    = toolkit
        self._arguments = None

    def __call__(self, * args, ** kwargs):
        # the arguments of the call in progress, captured for its `Operation` (`operation`)
        bound = self.signature.bind(* args, ** kwargs)
        bound.apply_defaults()
        self._arguments = dict(bound.arguments)
        try:
            return self.function(* bound.args, ** bound.kwargs)
        finally:
            self._arguments = None

    ##############################
    #          Messages          #
    ##############################

    def message(self, key, ** kwargs):
        """ The message `key` : its own, else the one of its toolkit (the shared ones) """
        if key in self.messages: return super().message(key, ** kwargs)
        return self.toolkit.message(key, ** kwargs)

    def error(self, code, ** kwargs):
        """ The `CardError` `code` (its message in the language of the toolkit) """
        return CardError(code, get_translation(self.message(code, ** kwargs), self.toolkit.lang))

    def log(self, message, ** kwargs):
        """ Logs the summary of the call (also recorded as the `summary` of its last operation) """
        if isinstance(message, str) and message in self.messages: message = self.message(message, ** kwargs)
        if self.toolkit.operations:
            self.toolkit.operations[-1].summary = get_translation(message, self.toolkit.lang)
        super().log(message)

    ##############################
    #          Pipeline          #
    ##############################

    @contextmanager
    def operation(self, target, ** args):
        """
            Records the call in progress as an `Operation` on `target` (see the module docstring) and
            validates it ; the block fills `op.data` with the normalized values (its own checks) ;
            `args` : extra recorded arguments
        """
        arguments = dict(self._arguments or {})
        evidence  = arguments.pop('evidence', None)
        # a turn named by a string (`"T1"`) is the turn itself
        resolve   = getattr(self.toolkit, 'resolve_evidence', None)
        if resolve is not None: evidence = resolve(evidence)
        if self.target: arguments.pop(self.target, None)

        op = self.toolkit.record(
            self.name, target, {** arguments, ** args}, evidence, reason = arguments.get('reason', None)
        )
        try:
            self.toolkit.validate(op, evidence)
            yield op
        except CardError as error:
            self.toolkit.reject(op, error)
            raise

    @classmethod
    def card_of(cls, op):
        """ The name (of the store) of the card the operation `op` writes (the scope of its pass, checked
            again at the commit) """
        return op.data.get('name', None)

    @staticmethod
    def apply(state, op, *, t, source, base = None, ids = None):
        """
            Applies the accepted `op` to the `CardState` `state` (modified in place, with **new**
            objects) : returns `(changed object, details | None)`. Raises a `CardError` when it
            cannot apply. `source` : the provenance of the new version ; `base` : the state the
            writer worked on (its default special cards) ; `ids` : `{writer id : id}` of the agenda
            entries created by the unit (commit only)
        """
        raise NotImplementedError()

def has_apply(tool_class):
    """ Whether `tool_class` defines the application of an operation (`apply`) """
    return inspect.getattr_static(tool_class, 'apply') is not inspect.getattr_static(CardTool, 'apply')
