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
    The **layers** of the cards of an agent — what its conversations share, each one keeping a store of its own
    (`store : conversation`, see `base.py`) :
        - `Layer` : a shared layer, read by every conversation of the agent and never written by their writers — its
          `name`, its `access` (`open` : in the normal view of a conversation ; `announced` : never in it, announced by
          the prefetch and read by `read`) and its `roots` (the families of cards it may hold : the identity of the
          agent, `agent`, by default ; never a special card but the identity, nor the agenda) ;
        - `LayerSet` : the stores of the layers of an agent (`{directory}/memory/layers/{name}/`, stores with line ids,
          see `store/store.py`), one instance per agent directory (in memory : one per conversation, like the store of
          an in-memory agent), and the **occupant** of the agent — the conversation that holds it under
          `concurrency : exclusive` (see `publish.py`), persisted in `{directory}/memory/layers/occupant.json` (a restart
          keeps it) — and its **policy** (`policy.json`) : the definition of its layers (`access`, `roots`) and its policy
          of publication (`publishers`, `concurrency`), properties of the agent declared by the configurations of its
          conversations. A value is fixed by its first declaration (a new layer is added), a declaration contradicting a
          fixed value is refused (`PolicyMismatch`), a change is an admin's (`configure_policy`).
"""

import os
import json
import threading

from dataclasses import dataclass

from ...utils import MEMORY_DIR
from ..card import AGENT, AGENDA
from ..special import get_special
from ..store.store import CardStore

# `Layer.access`
OPEN        = 'open'
ANNOUNCED   = 'announced'
ACCESS      = (OPEN, ANNOUNCED)

# `{directory}/memory/{LAYERS_DIR}/{name}/`
LAYERS_DIR  = 'layers'
_OCCUPANT   = 'occupant.json'
_POLICY     = 'policy.json'

# the keys of the policy of publication fixed for the agent (the options of its gate stay those of each configuration)
POLICY_KEYS = ('publishers', 'concurrency')

_sets       = {}
_sets_lock  = threading.Lock()

@dataclass(frozen = True)
class Layer:
    name    : str
    access  : str   = OPEN
    roots   : tuple = (AGENT, )

    def __post_init__(self):
        object.__setattr__(self, 'roots', tuple(self.roots))
        if not isinstance(self.name, str) or not self.name or not self.name.replace('_', '').replace('-', '').isalnum():
            raise ValueError('The name of a layer is a slug, got {!r}'.format(self.name))
        if self.access not in ACCESS:
            raise ValueError('The access of the layer {!r} must be one of {}, got {!r}'.format(self.name, ACCESS, self.access))
        if not self.roots: raise ValueError('The layer {!r} holds no root'.format(self.name))
        for root in self.roots:
            if root == AGENDA or (root != AGENT and get_special(root) is not None):
                raise ValueError('The layer {!r} cannot hold the special card {!r}'.format(self.name, root))

    @property
    def is_open(self):
        return self.access == OPEN

    def covers(self, name, agent_card = AGENT):
        """ Whether the card `name` (of the store) belongs to a root of the layer — the identity under the displayed name
            of its card (`agent_card` : `totoro-gouts`) """
        for root in self.roots:
            prefix = agent_card if root == AGENT else root
            if name == root or name.startswith(prefix + '-'): return True
        return False

    def get_config(self):
        return {'access' : self.access, 'roots' : list(self.roots)}

    @classmethod
    def build(cls, name, config = None):
        """ The `Layer` `name` of `config` (`{access, roots}`, `None` : the defaults) """
        if isinstance(config, cls): return config
        config = dict(config or {})
        unknown = set(config) - {'access', 'roots'}
        if unknown: raise ValueError('Unknown option(s) of the layer {!r} : {}'.format(name, sorted(unknown)))
        return cls(name = name, ** config)

def build_layers(config):
    """ The `Layer`s of the option `layers` (`{name : {access, roots}}`, in order), `[]` for `None` / `{}` """
    if not config: return []
    if not isinstance(config, dict): raise ValueError('`layers` is `{{name : {{access, roots}}}}`, got {!r}'.format(config))
    return [Layer.build(name, value) for name, value in config.items()]

def check_layers(layers, families = ()):
    """ Raises a `ValueError` when a root of a layer is a family owned by a writing pass (`families`, `CardFamily`s) :
        the cards of a conversation only """
    for layer in layers:
        for root in layer.roots:
            for family in families:
                if family.contains(root) or (root != AGENT and root.startswith(family.name + '-')):
                    raise ValueError('The layer {!r} cannot hold the family {!r} of a writing pass'.format(layer.name, family.name))

class PolicyMismatch(ValueError):
    """ A configuration contradicting the policy of the layers of its agent (see `LayerSet.declare`) """

def publish_policy(publish):
    """ The part of a resolved option `publish` fixed for the agent (`POLICY_KEYS`), `None` for `None` """
    if not publish: return None
    publishers = publish.get('publishers', None)
    return {
        'publishers'    : publishers if isinstance(publishers, str) or publishers is None else [str(p) for p in publishers],
        'concurrency'   : publish.get('concurrency', None)
    }

class LayerSet:
    """
        Arguments :
            - path  : the directory of the layers (`{directory}/memory/layers`), `None` = in memory
    """
    def __init__(self, path = None):
        self.path   = path
        self.lock   = threading.RLock()
        self._stores    = {}
        self._occupant  = None
        self._policy    = {'layers' : {}, 'publish' : None}
        if path and os.path.isfile(os.path.join(path, _OCCUPANT)):
            with open(os.path.join(path, _OCCUPANT), encoding = 'utf-8') as file:
                self._occupant = json.load(file).get('conv', None)
        if path and os.path.isfile(os.path.join(path, _POLICY)):
            with open(os.path.join(path, _POLICY), encoding = 'utf-8') as file:
                policy = json.load(file)
            self._policy = {'layers' : dict(policy.get('layers', None) or {}), 'publish' : policy.get('publish', None)}

    @property
    def occupant(self):
        """ The id of the conversation holding the agent (`None` : none) """
        return self._occupant

    @property
    def policy(self):
        """ `{layers : {name : {access, roots}}, publish : {publishers, concurrency} | None}` (a copy) """
        with self.lock:
            return json.loads(json.dumps(self._policy))

    def __repr__(self):
        return '<LayerSet path={} layers={} occupant={}>'.format(self.path, list(self._stores), self._occupant)

    def store(self, name):
        """ The store of the layer `name` (opened at its first use) """
        with self.lock:
            if name not in self._stores:
                path = os.path.join(self.path, name) if self.path else None
                self._stores[name] = CardStore.at(path, line_ids = True)
            return self._stores[name]

    def stores(self, layers):
        """ `[(Layer, CardStore)]` of `layers`, in order """
        return [(layer, self.store(layer.name)) for layer in layers]

    def occupy(self, conv_id):
        """ Marks the conversation `conv_id` as the occupant of the agent (persisted) """
        with self.lock:
            if self._occupant == str(conv_id): return
            self._occupant = str(conv_id)
            self._write_occupant()

    def vacate(self, conv_id):
        """ Frees the agent when `conv_id` holds it : whether it did """
        with self.lock:
            if self._occupant != str(conv_id): return False
            self._occupant = None
            self._write_occupant()
            return True

    def declare(self, layers = (), publish = None):
        """
            Declares the layers `layers` (`Layer`s) and the policy of publication `publish` (a resolved option `publish`,
            `None` : not declared) of a configuration : a value not fixed yet is fixed (persisted), a fixed one must be
            equal — else a `PolicyMismatch`. A configuration may read a part of the layers only, and declare no
            publication (its conversation only reads the layers). In memory (`path = None`) : nothing is fixed
        """
        if not self.path: return
        publish = publish_policy(publish)
        with self.lock:
            fixed, changed = self._policy, False
            for layer in layers:
                current = fixed['layers'].get(layer.name, None)
                if current is None:
                    fixed['layers'][layer.name] = layer.get_config()
                    changed = True
                elif current != layer.get_config():
                    raise PolicyMismatch('The layer {!r} of the agent is {}, the configuration declares {}'.format(
                        layer.name, current, layer.get_config()
                    ))
            if publish is not None:
                if fixed['publish'] is None:
                    fixed['publish'] = publish
                    changed = True
                elif fixed['publish'] != publish:
                    raise PolicyMismatch('The policy of publication of the agent is {}, the configuration declares {}'.format(
                        fixed['publish'], publish
                    ))
            if changed: self._write_policy()

    def configure(self, layers = None, publish = False):
        """ The change of the policy by an admin : `layers` (`{name : {access, roots} | None}`, `None` : the layer
            forgotten), `publish` (a resolved option `publish`, `None` : no publication, `False` : unchanged) """
        with self.lock:
            for name, config in (layers or {}).items():
                if config is None: self._policy['layers'].pop(name, None)
                else:              self._policy['layers'][name] = Layer.build(name, config).get_config()
            if publish is not False: self._policy['publish'] = publish_policy(publish)
            self._write_policy()

    def _write_policy(self):
        if not self.path: return
        os.makedirs(self.path, exist_ok = True)
        target = os.path.join(self.path, _POLICY)
        with open(target + '.tmp', 'w', encoding = 'utf-8') as file:
            json.dump(self._policy, file, ensure_ascii = False, indent = 2)
        os.replace(target + '.tmp', target)

    def _write_occupant(self):
        if not self.path: return
        os.makedirs(self.path, exist_ok = True)
        target = os.path.join(self.path, _OCCUPANT)
        with open(target + '.tmp', 'w', encoding = 'utf-8') as file:
            json.dump({'conv' : self._occupant}, file)
        os.replace(target + '.tmp', target)

    def save(self, *, index = False):
        for store in list(self._stores.values()): store.save(index = index)

    @classmethod
    def open(cls, directory):
        """ The layers of the agent `directory` (one instance per directory), a new in-memory set when `None` """
        if directory is None: return cls(None)
        path = os.path.abspath(os.path.join(directory, MEMORY_DIR, LAYERS_DIR))
        with _sets_lock:
            if path not in _sets: _sets[path] = cls(path)
            return _sets[path]

    @classmethod
    def opened_stores(cls, directory):
        """ The stores of the layers of `directory` already open (`[]` : none, nothing is loaded) """
        if directory is None: return []
        with _sets_lock:
            layers = _sets.get(os.path.abspath(os.path.join(directory, MEMORY_DIR, LAYERS_DIR)), None)
        return list(layers._stores.values()) if layers is not None else []

    @classmethod
    def configure_policy(cls, directory, *, layers = None, publish = False):
        """ The change of the policy of the agent `directory` by an admin (see `configure`) """
        cls.open(directory).configure(layers, publish)

    @classmethod
    def release(cls, directory):
        """ Forgets the layers of `directory` (persisted first) : the next `open` reloads them """
        if directory is None: return
        path = os.path.abspath(os.path.join(directory, MEMORY_DIR, LAYERS_DIR))
        with _sets_lock:
            layers = _sets.pop(path, None)
        if layers is None: return
        layers.save(index = True)
        for name in list(layers._stores): CardStore.release_path(os.path.join(path, name))
