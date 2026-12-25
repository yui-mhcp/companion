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
    `CardPlacement` : where the cards of a conversation live and what it shares with the other conversations of its
    agent — the options `store`, `owner`, `groups`, `layers` and `publish` of the `cards` memory, validated together
    and analysed once per configuration (`CardPlacement.of`, cached) : the instance of the memory and the hooks of its
    class (`admit`, `serial_admission`, `vacate`, which receive the raw options) read the same object.

        - `store`   : `conversation` (the default : the store of the conversation, `{conv_dir}/memory/cards/`) or
          `agent` (the store of the agent, shared by its conversations, for **one user**) ;
        - `owner`   : the participants a store of the agent admits (`None` : any, one per session) ;
        - `groups`  : whether the writer writes a room (a conversation of kind `group`) ;
        - `layers`  : the shared layers of the agent (`space/layer.py`), with a store of the conversation only ;
        - `publish` : the policy of publication into the layers (`publishers` : `all` or the ids of the
          conversations, `concurrency` : `parallel` or `exclusive`, `gate` : the options of the gate), with layers only
          (see `gate/face.py`).

    The layers and the policy of publication are those of the agent (`declare` : fixed by their first declaration, a
    contradiction refuses the turn, `policy`).
"""

import json

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Tuple

from ..admission import MemoryAdmissionError
from .options import resolve_options
from .space import Layer, LayerSet, PolicyMismatch, build_layers

# the placements of the store (`store`) : the agent's (one user), the conversation's (the default)
AGENT_STORE         = 'agent'
CONVERSATION_STORE  = 'conversation'
STORES  = (AGENT_STORE, CONVERSATION_STORE)
DEFAULT_STORE       = CONVERSATION_STORE

# `publish.concurrency`, `publish.publishers`
PARALLEL    = 'parallel'
EXCLUSIVE   = 'exclusive'
ALL         = 'all'

# the defaults of the option `publish` (`publishers` is required)
PUBLISH     = {'publishers' : None, 'concurrency' : PARALLEL, 'gate' : {}}
# the options of the gate itself, besides the kwargs of its `GateQuestions` (see `gate/face.py`) : the dry run, the
# budget of the lines of a pass (in tokens : the cards beyond it are decided by the next passes), the patterns of the
# filter by cap (`caps` : `{private | layer : [patterns]}`) and the cap of a line naming a person of the conversation
# (`names` : `private` | `announced`), the tokens of the lines shown with a card (`card_lines_tokens`), the questions
# asked at once (`workers`)
GATE        = {'dry_run' : False, 'batch_tokens' : 3000, 'caps' : {}, 'names' : 'private', 'card_lines_tokens' : 150, 'workers' : 1}
# the kwargs of the `GateQuestions` accepted in `publish.gate`
GATE_QUESTIONS  = ('template', 'model', 'lang', 'agent_name')

# the options of the `cards` memory read by the placement
PLACEMENT_KEYS  = ('store', 'owner', 'groups', 'layers', 'publish')

@dataclass(frozen = True)
class CardPlacement:
    store   : str   = DEFAULT_STORE
    owner   : Tuple[Any, ...]   = None
    groups  : bool  = False
    layers  : Tuple[Layer, ...] = ()
    publish : Dict[str, Any]    = None      # resolved (`publish_options`), shared by the cache : never mutated

    def __post_init__(self):
        check_store(self.store, self.owner, self.layers)

    @property
    def is_agent_store(self):
        return self.store == AGENT_STORE

    def is_publisher(self, conv):
        """ Whether `conv` publishes into the layers (never an inner conversation : what it learns reaches its parent)
            """
        if self.publish is None or getattr(conv, 'is_inner', False): return False
        publishers = self.publish['publishers']
        return publishers == ALL or str(conv.id) in publishers

    def is_exclusive(self, conv):
        """ Whether `conv` holds the agent while it is active : a publisher under `exclusive`, of an agent on disk """
        return self.is_publisher(conv) and self.publish['concurrency'] == EXCLUSIVE and conv.directory is not None

    def declare(self, layer_set):
        """ Declares the layers and the policy of publication to the `LayerSet` of the agent : a contradiction of its
            policy refuses the turn (`MemoryAdmissionError`, `policy`) """
        if not self.layers: return
        try:
            layer_set.declare(self.layers, publish = self.publish)
        except PolicyMismatch as e:
            raise MemoryAdmissionError('policy', str(e))

    def admit(self, conv):
        """ The part of the admission of a turn in `conv` the placement decides alone (see `CardMemoryBase.admit`) : the
            policy of the agent agreed with (in memory : nothing is fixed) """
        if self.layers and conv.directory is not None: self.declare(LayerSet.open(conv.directory))

    def get_config(self):
        """ The options of the placement persisted with the memory : `store` always (its default may change), the other
            ones when they are not the defaults """
        return {
            'store'     : self.store,
            ** ({'owner' : list(self.owner)} if self.owner is not None else {}),
            ** ({'groups' : True} if self.groups else {}),
            ** ({'layers' : {layer.name : layer.get_config() for layer in self.layers}} if self.layers else {}),
            ** ({'publish' : dict(self.publish)} if self.publish is not None else {})
        }

    @classmethod
    def of(cls, config):
        """ The placement of the options `config` of a `cards` memory (its other options are ignored), analysed once per
            configuration """
        config = {key : config.get(key, None) for key in PLACEMENT_KEYS}
        # never sorted : the order of the layers is their order of merge
        return _placement(json.dumps(config, default = str))

    @classmethod
    def build(cls, *, store = DEFAULT_STORE, owner = None, groups = False, layers = None, publish = None):
        """ The placement of the options (`ValueError` for an invalid one) """
        check_store(store, owner, layers)
        layers = tuple(build_layers(layers))
        return cls(
            store = store, owner = tuple(owner) if owner is not None else None, groups = bool(groups), layers = layers,
            publish = publish_options(publish, layers)
        )

@lru_cache(maxsize = 64)
def _placement(key):
    config = json.loads(key)
    return CardPlacement.build(
        store   = config['store'] if config['store'] is not None else DEFAULT_STORE,
        owner   = config['owner'], groups = config['groups'], layers = config['layers'], publish = config['publish']
    )

def check_store(store, owner = None, layers = None):
    """ Raises a `ValueError` for an unknown placement (`store`), an `owner` out of a store of the agent, or `layers` out
        of a store of the conversation """
    if store not in STORES: raise ValueError('`store` must be one of {}, got {!r}'.format(STORES, store))
    if layers and store != CONVERSATION_STORE:
        raise ValueError('`layers` are shared by the stores of the conversations (`store : {}`)'.format(CONVERSATION_STORE))
    if owner is not None and store != AGENT_STORE:
        raise ValueError('`owner` is the guard of a store of the agent (`store : {}`)'.format(AGENT_STORE))
    if owner is not None and (isinstance(owner, str) or not all(isinstance(o, (str, int)) for o in owner)):
        raise ValueError('`owner` is a list of participant ids, got {!r}'.format(owner))

def publish_options(publish, layers):
    """ The resolved option `publish` (see the module docstring), `None` for `None` / `False` — `ValueError` without
        `layers`, without `publishers`, or for `publishers : all` without `exclusive` """
    if publish is None or publish is False: return None
    publish = resolve_options('publish', publish, PUBLISH)
    if not layers: raise ValueError('`publish` needs shared `layers`')
    publishers = publish['publishers']
    if publishers != ALL and not (isinstance(publishers, (list, tuple)) and all(isinstance(p, (str, int)) for p in publishers)):
        raise ValueError('`publish.publishers` is `all` or a list of conversation ids, got {!r}'.format(publishers))
    if publishers != ALL: publish['publishers'] = [str(p) for p in publishers]
    if publish['concurrency'] not in (PARALLEL, EXCLUSIVE):
        raise ValueError('`publish.concurrency` must be `{}` or `{}`, got {!r}'.format(PARALLEL, EXCLUSIVE, publish['concurrency']))
    if publishers == ALL and publish['concurrency'] != EXCLUSIVE:
        raise ValueError('`publish.publishers : all` requires `concurrency : {}`'.format(EXCLUSIVE))
    gate = publish['gate']
    if gate is not False:
        gate = {} if gate is None or gate is True else dict(gate)
        unknown = set(gate) - set(GATE) - set(GATE_QUESTIONS)
        if unknown: raise ValueError('Unknown `publish.gate` option(s) : {}'.format(sorted(unknown)))
        if gate.get('names', 'private') not in ('private', 'announced'):
            raise ValueError('`publish.gate.names` must be `private` or `announced`, got {!r}'.format(gate['names']))
        if 'caps' in gate: gate['caps'] = gate_caps(gate['caps'], layers)
        publish['gate'] = gate
    return publish

def gate_caps(caps, layers):
    """ The option `publish.gate.caps` validated against `layers` (`{private | layer : [patterns]}`, see
        `gate/filter.py`) — `ValueError` for an unknown key or an invalid pattern """
    from .gate.filter import compile_caps

    try:
        compile_caps(caps, layers)
    except ValueError as e:
        raise ValueError('`publish.gate.caps` : {}'.format(e))
    return {key : list(patterns or ()) for key, patterns in (caps or {}).items()}
