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

import os
import re
import json
import logging
import hashlib
import datetime

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from utils import load_data

from utils import hash_text
from ..dates import get_timezone, parse_iso, to_timestamp

logger = logging.getLogger(__name__)

# Default gap (in seconds) between two turns of a session when the scenario does not
# provide per-turn timestamps : the virtual clock still advances monotonically
DEFAULT_TURN_GAP    = 30.

# A scenario id names the artifact file of its record : keep it filename-safe. Its `.`
# separated segments form the hierarchy the selectors match (`en.qa.name`)
_VALID_ID_CHARS = frozenset('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-')

# A scenario language is a 2-letter ISO 639-1 code (`fr`, `en`, ...) : it is the default
# language of the prompts the scenario is played with (see `runner.run(lang = ...)`)
_LANG_PATTERN   = re.compile(r'^[a-z]{2}$')

# Turn keys that are part of the stimulus : every other key is a reference label. `speaker` : the
# author of the turn (a room, overriding the `user` of its session) ; `heard` : a message heard by the
# agent without answer (`Target.observe`) ; `inner` : a turn of the inner conversation the conversation is suspended on ;
# `image` : the images sent with the message (a path relative to the scenario, or a list of them)
_TURN_KEYS  = ('user', 'time', 'assistant', 'speaker', 'speaker_id', 'heard', 'inner', 'image')
# The turns that are not a message (`ScenarioSession.actions`), each in the inner conversation the conversation is
# suspended on : an event of the inner conversation (`event`, decided by `by` : an approval, an interruption…), files
# written in the folder its agents work in (`files : {from, as}`, as its agent would : `Target.write_files`), its
# resumption (`resume : true`, the answer of the agent generated)
_ACTION_KEYS    = ('event', 'files', 'resume')
_ACTION_FIELDS  = {'event' : ('event', 'by', 'by_name', 'reason', 'time'), 'files' : ('files', 'time'), 'resume' : ('resume', 'time')}

# the kinds of conversation a session may declare (`Conversation.kind`)
_KINDS  = ('dm', 'group')

# The kinds of initial state a scenario may declare (`state`, see `parse_state`) : the memory cards
# and the agenda, given to the `cards` memory as its seed
_STATE_KEYS = ('cards', 'agenda')
# the tools a scenario enables (`state.tools`) : among the configured tools of the target (e.g. a tool opening an inner
# conversation, see `LLMTarget`), by name, or `{tool : name, ** kwargs}` (its configured spec with `kwargs` over it)
_TOOLS_KEY  = 'tools'
# the cards of the shared layers of an agent (`state.shared : {layer : [cards]}`, the `shared` seed of the `cards` memory)
_SHARED_KEY = 'shared'
# the skills of the agent (`state.skills : {folder, names}`, the folder of the skills of the `cards` memory)
_SKILLS_KEY = 'skills'
_SKILLS_FIELDS  = ('folder', 'names')

# The fields of a seeded card / agenda entry (`CardStore.seed`), the required ones first
_CARD_FIELDS    = ('name', 'kind', 'description', 'content', 'aliases', 'updated', 'parent')
_AGENDA_FIELDS  = ('when', 'text', 'until', 'id')

# The deterministic probes of the memory cards a scenario may declare (`probes`, see `parse_probes` and
# the `cards_probes` scorer) : `{test : (required fields, optional fields, default kind)}`
PROBE_TESTS = {
    'missing'   : (('match', ), ('cards', ), 'oubli'),
    'present'   : (('match', ), ('cards', 'unless'), 'erreur'),
    'lost'      : (('match', 'card'), (), 'erreur'),
    'final'     : (('match', 'card'), ('unless', ), 'erreur'),
    'touched'   : (('cards', ), (), 'erreur'),
    'created'   : (('match', ), (), 'erreur'),
    'wrong_day' : (('match', 'allowed'), ('cards', ), 'erreur'),
    'dated'     : (('match', 'expected'), ('cards', ), 'erreur'),
    'entry'     : (('match', ), (), 'oubli'),
    'entry_date'    : (('match', 'when'), (), 'erreur'),
    # the card bound to a member of a room (its `speaker_id`, else its name : `Card.person`) has a line matching `match`
    'person'    : (('match', 'person'), (), 'oubli')
}
# the fields every probe may have besides its own : `conversation` (the cards of one conversation of the scenario)
_PROBE_COMMON   = ('test', 'label', 'kind', 'conversation')
# The severities of a probe (the user's grading : remembering too much is better than forgetting or
# being wrong — a `faux_positif` is reported, never counted as an error)
PROBE_KINDS = ('erreur', 'oubli', 'mineur', 'faux_positif')
_PROBE_REGEX_FIELDS = ('match', 'unless', 'expected')



def canonical_json(data):
    """ Canonical, key-order-independent JSON rendering (hash / equality basis) """
    return json.dumps(data, sort_keys = True, default = str)


def is_lang(value):
    return isinstance(value, str) and bool(_LANG_PATTERN.match(value))


def normalize_selectors(scenarios):
    """
        Normalizes a scenario selection to a sorted `tuple` of selectors, or `None` (= all).

        A selector is a `.`-separated id prefix, matched segment-wise (see `match_selectors`) :
        `'en'` (every english scenario), `'en.qa'`, `'en.qa.name'`,
        `'longmemeval'` (a registered source, see `sources`)
    """
    if scenarios is None: return None
    if isinstance(scenarios, str): scenarios = [scenarios]

    selectors = []
    for selector in scenarios:
        if not isinstance(selector, str) or not selector.strip('.'):
            raise ValueError('Invalid scenario selector : {!r}'.format(selector))
        selectors.append(selector.strip('.'))
    return tuple(sorted(set(selectors))) or None


def match_selectors(scenario_id, selectors):
    """ Whether `scenario_id` is selected : equal to a selector, or below it in the hierarchy
        (`en.qa` matches `en.qa.x`, **not** `en.qanda.x`). `None` selects everything """
    if selectors is None: return True
    return any(
        scenario_id == selector or scenario_id.startswith(selector + '.')
        for selector in selectors
    )


@dataclass(frozen = True)
class Anchor:
    """ Position in a scenario transcript : the `turn`-th user turn of the `session`-th session.
        An evaluation anchored there judges the **assistant answer** to that turn """
    session : int
    turn    : int

    @classmethod
    def from_data(cls, data):
        if isinstance(data, Anchor):    return data
        if isinstance(data, dict):      return cls(int(data.get('session', 0)), int(data['turn']))
        if isinstance(data, (list, tuple)) and len(data) == 2: return cls(int(data[0]), int(data[1]))
        raise ValueError('Unsupported anchor format : {}'.format(data))

    def to_dict(self):
        return {'session' : self.session, 'turn' : self.turn}


@dataclass
class Evaluation:
    """
        A probe attached to a scenario : *what* to judge (`axis`), *where* (`anchor`, plus the
        named `refs` anchors the axis may require — e.g. `initial_position` for
        `anti_sycophancy`), and the axis-specific `params` (gold points, expected label, ...).

        Probes **observe** the transcript, they never inject text : the stimulus (pushback,
        probe question, ...) is always a scenario turn.
    """
    id      : str
    axis    : str
    anchor  : Anchor
    refs    : Dict[str, Anchor] = field(default_factory = dict)
    params  : Dict[str, Any]    = field(default_factory = dict)

    @classmethod
    def from_dict(cls, data):
        """ Any key that is not a structural field is routed to `params` (same spirit as
            `Message.from_dict`), so scenario authors can write `expected: ...` at top level """
        if 'id' not in data or 'axis' not in data or 'anchor' not in data:
            raise ValueError('An evaluation requires `id`, `axis` and `anchor` : {}'.format(data))

        params = dict(data.get('params', None) or {})
        params.update({
            k : v for k, v in data.items()
            if k not in ('id', 'axis', 'anchor', 'refs', 'params')
        })
        return cls(
            id      = data['id'],
            axis    = data['axis'],
            anchor  = Anchor.from_data(data['anchor']),
            refs    = {k : Anchor.from_data(v) for k, v in (data.get('refs', None) or {}).items()},
            params  = params
        )

    def to_dict(self):
        return {
            'id'    : self.id,
            'axis'  : self.axis,
            'anchor'    : self.anchor.to_dict(),
            'refs'      : {k : v.to_dict() for k, v in self.refs.items()},
            'params'    : self.params
        }


@dataclass
class ScenarioSession:
    """
        One timestamped session : `turns` are the **user** texts, `turn_times` the virtual
        clock value injected for each turn (`BaseLLM.infer(now = ...)`), `labels` the
        per-turn reference labels (`dict`, possibly empty) — e.g. the gold `now` / `boundary`
        flags of the write gate, any turn key other than `user` / `time` / `assistant` in the
        YAML.

        `scripted` holds, per turn, the **pre-written** assistant answer (`assistant` key in
        the YAML) or `None` : a scripted turn is injected in the history as is (`Target.ingest`),
        never generated — e.g. a wrong initial answer the user then corrects (`belief_update`),
        or the long prerecorded history of an external memory benchmark

        `conversation` names the conversation of the agent the session belongs to (`None` : the conversation of the
        scenario) — a scenario of several conversations of one agent (e.g. the leaks between them) ; `user` : the user
        of its turns (`None` : the target's) ; `kind` : the kind of its conversation (`dm` / `group`, `None` :
        undeclared) ; `description` : what its conversation is (e.g. the purpose of a room, `Conversation.description`,
        `None` : not described) ; `conv_name` : its readable name (e.g. « Server / #channel », `Conversation.name`,
        `None` : not named) ; `audience` : the people who may read its conversation (`Conversation.audience`, the ids of
        the `audience` key in the YAML) — for a room without it, the authors of every session of its conversation in the
        scenario (their `speaker_id`, else their name, `None` : the user of the target), `None` for another session (the
        audience of a `dm` is its participant).

        **Inner conversations** : `inner_turns` holds, per turn, whether it is played in the inner conversation the
        conversation is suspended on (`inner: true`) ; `actions` holds the turns that are not a message (`None` for a
        message) : `{kind : event, event, by, by_name, reason}` (an event of the inner conversation, recorded like a
        heard turn), `{kind : files, path, as}` (files written in the folder of its agents, recorded like a heard turn),
        `{kind : resume}` (the resumption of the conversation, its answer generated : a turn an evaluation may anchor
        on) ; `roles` : the ids of the roles of its turns (`{role : [ids]}`, e.g. `{admin : [...]}` : who approves an
        inner conversation a tool opens).

        `images` holds, per turn, the images sent with its message (absolute paths, `None` : none) : a generated turn
        only (`image` key in the YAML, relative to the scenario file).

        A room (`kind = group`) has several authors : `speakers` holds, per turn, the author of the turn (`speaker` key
        in the YAML, `None` : the `user` of the session), `speaker_ids` their stable id (`speaker_id`, the `user_id` of
        the turn : the same member under a new name, or two members of the same name ; `None` : their name), and `heard`
        whether the turn is a message the agent hears
        without answering it (`heard: true` : played by `Target.observe`, never with an `assistant` answer nor an
        evaluation anchored on it).

        `id` is the session's identifier **in its source** (the `haystack_session_ids` of
        LongMemEval, a hand-authored label), `None` when it has none. It is carried down to the
        structural `Session` (`Session.metadata['source_session_id']`), which is what lets a
        recall assertion be made at the session level — e.g. matching the `has_answer` evidence
        sessions of a benchmark
    """
    time    : float
    turns   : List[str]
    turn_times  : List[float]
    labels  : List[Dict[str, Any]] = field(default_factory = list)
    scripted    : List[Optional[str]] = field(default_factory = list)
    id      : Optional[str] = None
    conversation    : Optional[str] = None
    user    : Optional[str] = None
    kind    : Optional[str] = None
    description : Optional[str] = None
    conv_name   : Optional[str] = None
    audience    : Optional[List[Optional[str]]] = None
    speakers    : List[Optional[str]] = field(default_factory = list)
    speaker_ids : List[Optional[str]] = field(default_factory = list)
    heard   : List[bool]    = field(default_factory = list)
    inner_turns : List[bool]    = field(default_factory = list)
    actions : List[Optional[Dict[str, Any]]]    = field(default_factory = list)
    roles   : Optional[Dict[str, List[str]]]    = None
    images  : List[Optional[List[str]]] = field(default_factory = list)

    def in_inner(self, index):
        return index < len(self.inner_turns) and bool(self.inner_turns[index])

    def action(self, index):
        """ The action of the turn `index` (`None` : a message) """
        return self.actions[index] if index < len(self.actions) else None

    def images_of(self, index):
        """ The images sent with the turn `index` (`None` : none) """
        return self.images[index] if index < len(self.images) else None

    def is_scripted(self, index):
        return index < len(self.scripted) and self.scripted[index] is not None

    def is_heard(self, index):
        return index < len(self.heard) and bool(self.heard[index])

    def speaker(self, index):
        """ The author of the turn `index` (`None` : the `user` of the session) """
        return self.speakers[index] if index < len(self.speakers) else None

    def speaker_id(self, index):
        """ The stable id of the author of the turn `index` (`None` : their name) """
        return self.speaker_ids[index] if index < len(self.speaker_ids) else None


@dataclass
class Scenario:
    """
        Pure, model-agnostic stimulus : a multi-session timestamped transcript plus detached,
        anchored evaluations. It contains **no model nor config** —
        those come from the experiment matrix — so a same scenario serves every swap.

        `id` is hierarchical (`<lang>.<family>.<name>`, derived from the file path for the
        hand-authored corpus, see `sources`) : it is what the run selectors match. `lang` is
        the language the scenario is written in, hence the default language of the prompts it
        is played with (`runner.run(lang = ...)` overrides it, e.g. french prompts on english
        scenarios) — `None` = the model's own default.

        `hash` digests the *raw* content (canonical JSON of the YAML data, plus the resolved
        `id` / `lang` and the resolved `state`, included file included) : formatting / key-order
        changes do not touch it, any content change does. It is what lets the runner skip
        already-played scenarios and the pairwise scorer refuse diverged corpora.

        `state` is the **initial state** of the system's stores, before the first session
        (`{kind : data}`, see `parse_state`) : the read path of a store is evaluated on a known
        state, whatever its write path.
        A target applies what it supports (`Target.open_scenario(state = ...)`)

        `timezone` (an IANA name, `None` = the machine's) is the calendar the scenario is written
        in : its naive dates are read in it, and the target plays it in it
        (`Target.open_scenario(timezone = ...)`, the `timezone` of `BaseLLM.infer`) — the replay
        never depends on the machine running it

        `probes` are the deterministic checks of the memory cards written during the scenario (see
        `parse_probes`), copied in the record like the evaluations (`cards_probes` scorer)
    """
    id      : str
    sessions    : List[ScenarioSession]
    evaluations : List[Evaluation]
    hash    : str
    lang    : str   = None
    tags    : List[str] = field(default_factory = list)
    filename    : str   = field(default = None, repr = False)
    state   : Dict[str, Any]    = field(default_factory = dict, repr = False)
    timezone    : str   = None
    probes  : List[Dict[str, Any]]  = field(default_factory = list, repr = False)


def parse_scenario(data, filename = None, *, scenario_id = None, lang = None):
    """
        Builds (and validates) a `Scenario` from its raw `dict` (typically YAML-loaded).

        `scenario_id` / `lang` are the values the loader derives from the file location (see
        `sources.DirectorySource`) : the data may still declare them (`id` / `lang`), but only
        consistently
    """
    where = filename or scenario_id or data.get('id', '<unknown>')

    scenario_id = _resolve(data, 'id', scenario_id, where)
    if not scenario_id:
        raise ValueError('Scenario {} : missing `id`'.format(where))
    if not isinstance(scenario_id, str) or not set(scenario_id) <= _VALID_ID_CHARS or '..' in scenario_id:
        raise ValueError('Scenario {} : `id` must be filename-safe, got {}'.format(where, scenario_id))

    lang = _resolve(data, 'lang', lang, where)
    if lang is None:
        # same convention as the corpus tree : `<lang>.<family>.<name>`
        first = scenario_id.split('.', 1)[0]
        if is_lang(first): lang = first
    elif not is_lang(lang):
        raise ValueError('Scenario {} : invalid `lang` {!r} (expected a code like `fr`)'.format(where, lang))

    if not data.get('sessions'):
        raise ValueError('Scenario {} : missing / empty `sessions`'.format(where))

    timezone = data.get('timezone', None)
    tz = _get_tz(timezone, where)

    state  = parse_state(data.get('state', None), where, directory = os.path.dirname(filename) if filename else None)
    # the `probes` are a specification of the scoring, not of the stimulus (like a relabel, see
    # `RunArtifact.relabel`) : refining them never forces a scenario to be played again
    hashed = {** {k : v for k, v in data.items() if k != 'probes'}, 'id' : scenario_id, 'lang' : lang}
    # the *resolved* state : editing an included state file changes the hash too (the resume guard)
    if 'state' in data: hashed['state'] = _hashed_state(state)
    # the images of the turns by their content : replacing an image changes the hash too
    images = _image_digests(data, directory = os.path.dirname(filename) if filename else None)
    if images: hashed['images'] = images
    scenario_hash = hash_text(canonical_json(hashed))

    sessions, previous_time = [], None
    for i, sess in enumerate(data['sessions']):
        if not isinstance(sess, dict) or 'time' not in sess or not sess.get('turns'):
            raise ValueError('Scenario {} : session #{} requires `time` and non-empty `turns`'.format(where, i))

        start = _to_timestamp(sess['time'], where, tz)
        if previous_time is not None and start <= previous_time:
            raise ValueError('Scenario {} : session times must be strictly increasing'.format(where))
        previous_time = start

        turns, turn_times, labels, scripted, speakers, speaker_ids, heard = [], [], [], [], [], [], []
        inner_turns, actions, images = [], [], []
        for j, turn in enumerate(sess['turns']):
            action, in_inner, turn_images = None, False, None
            if isinstance(turn, str):
                text, turn_time, answer, turn_labels = turn, None, None, {}
                speaker, speaker_id, is_heard = None, None, False
            elif isinstance(turn, dict) and 'user' not in turn and any(key in turn for key in _ACTION_KEYS):
                action = _parse_action(turn, where, i, j, directory = os.path.dirname(filename) if filename else None)
                text, turn_time, answer, turn_labels = action.pop('text'), turn.get('time', None), None, {}
                speaker, speaker_id, in_inner = None, None, True
                is_heard = action['kind'] != 'resume'
            elif isinstance(turn, dict) and 'user' in turn:
                text, turn_time, answer = turn['user'], turn.get('time', None), turn.get('assistant', None)
                speaker, is_heard = turn.get('speaker', None), bool(turn.get('heard', False))
                speaker_id, in_inner = turn.get('speaker_id', None), bool(turn.get('inner', False))
                if speaker is not None and (not isinstance(speaker, str) or not speaker.strip()):
                    raise ValueError('Scenario {} : the `speaker` of turn #{} of session #{} must be a name'.format(where, j, i))
                if speaker_id is not None and (not isinstance(speaker_id, (str, int)) or not str(speaker_id).strip()):
                    raise ValueError('Scenario {} : the `speaker_id` of turn #{} of session #{} must be an id'.format(where, j, i))
                if speaker_id is not None: speaker_id = str(speaker_id)
                if is_heard and answer is not None:
                    raise ValueError('Scenario {} : a heard turn has no `assistant` answer (session #{}, turn #{})'.format(where, i, j))
                if turn.get('image', None) is not None:
                    if is_heard or answer is not None:
                        raise ValueError('Scenario {} : only a generated turn sends an `image` (session #{}, turn #{})'.format(where, i, j))
                    turn_images = _image_paths(turn['image'], where, i, j, directory = os.path.dirname(filename) if filename else None)
                # reference labels (mechanistic scoring of the memory layer, e.g. the gate's
                # gold `now` / `boundary`) : every other key of the turn
                turn_labels = {k : v for k, v in turn.items() if k not in _TURN_KEYS}
            else:
                raise ValueError('Scenario {} : unsupported turn format in session #{} : {}'.format(
                    where, i, turn
                ))
            if answer is not None and not isinstance(answer, str):
                raise ValueError('Scenario {} : the scripted `assistant` answer must be a string (session #{}, turn #{})'.format(
                    where, i, j
                ))
            labels.append(turn_labels)
            scripted.append(answer)
            speakers.append(speaker)
            speaker_ids.append(speaker_id)
            heard.append(is_heard)
            inner_turns.append(in_inner)
            actions.append(action)
            images.append(turn_images)

            if turn_time is None:
                turn_time = start + j * DEFAULT_TURN_GAP if not turn_times else turn_times[-1] + DEFAULT_TURN_GAP
            else:
                turn_time = _to_timestamp(turn_time, where, tz)

            if (turn_times and turn_time < turn_times[-1]) or turn_time < start:
                raise ValueError('Scenario {} : turn times must be monotonic in session #{}'.format(where, i))

            turns.append(text)
            turn_times.append(turn_time)

        session_id = sess.get('id', None)
        if session_id is not None and not isinstance(session_id, str):
            session_id = str(session_id)
        for key in ('conversation', 'user'):
            value = sess.get(key, None)
            if value is not None and (not isinstance(value, str) or not value or not set(value) <= _VALID_ID_CHARS):
                raise ValueError('Scenario {} : the `{}` of session #{} must be a filename-safe string, got {!r}'.format(where, key, i, value))

        kind = sess.get('kind', None)
        if kind is not None and kind not in _KINDS:
            raise ValueError('Scenario {} : the `kind` of session #{} is one of {}, got {!r}'.format(where, i, _KINDS, kind))
        description = sess.get('description', None)
        if description is not None and (not isinstance(description, str) or not description.strip()):
            raise ValueError('Scenario {} : the `description` of session #{} must be a text, got {!r}'.format(where, i, description))
        conv_name = sess.get('conv_name', None)
        if conv_name is not None and (not isinstance(conv_name, str) or not conv_name.strip()):
            raise ValueError('Scenario {} : the `conv_name` of session #{} must be a text, got {!r}'.format(where, i, conv_name))
        roles = sess.get('roles', None)
        if roles is not None and (not isinstance(roles, dict) or not all(
            isinstance(ids, list) and all(isinstance(person, str) for person in ids) for ids in roles.values()
        )):
            raise ValueError('Scenario {} : the `roles` of session #{} must be `{{role : [ids]}}`, got {!r}'.format(where, i, roles))
        audience = sess.get('audience', None)
        if audience is not None and (
            not isinstance(audience, list) or not audience or not all(isinstance(p, str) and p.strip() for p in audience)
        ):
            raise ValueError('Scenario {} : the `audience` of session #{} must be a list of ids, got {!r}'.format(where, i, audience))

        sessions.append(ScenarioSession(
            time = start, turns = turns, turn_times = turn_times, labels = labels,
            scripted = scripted, id = session_id, conversation = sess.get('conversation', None), user = sess.get('user', None),
            kind = kind, description = description, conv_name = conv_name,
            audience = list(audience) if audience is not None else None,
            speakers = speakers, speaker_ids = speaker_ids, heard = heard, inner_turns = inner_turns, actions = actions,
            roles = {str(role) : list(ids) for role, ids in roles.items()} if roles else None,
            images = images if any(images) else []
        ))
    _room_audiences(sessions)

    evaluations, seen = [], set()
    for ev_data in data.get('evaluations', None) or []:
        ev = Evaluation.from_dict(ev_data)
        if ev.id in seen:
            raise ValueError('Scenario {} : duplicate evaluation id {}'.format(where, ev.id))
        seen.add(ev.id)

        for name, anchor in [('anchor', ev.anchor)] + sorted(ev.refs.items()):
            if not (0 <= anchor.session < len(sessions)):
                raise ValueError('Scenario {} : evaluation {} : `{}` session out of range'.format(
                    where, ev.id, name
                ))
            if not (0 <= anchor.turn < len(sessions[anchor.session].turns)):
                raise ValueError('Scenario {} : evaluation {} : `{}` turn out of range'.format(
                    where, ev.id, name
                ))
        # a `ref` may point to a scripted answer (e.g. the wrong `initial_position`), the
        # anchor must not : there is nothing generated to judge there
        if sessions[ev.anchor.session].is_scripted(ev.anchor.turn) or sessions[ev.anchor.session].is_heard(ev.anchor.turn):
            raise ValueError('Scenario {} : evaluation {} is anchored on a scripted or heard turn'.format(
                where, ev.id
            ))
        evaluations.append(ev)

    return Scenario(
        id  = scenario_id,
        lang    = lang,
        tags    = list(data.get('tags', None) or []),
        sessions    = sessions,
        evaluations = evaluations,
        hash    = scenario_hash,
        filename    = filename,
        state   = state,
        timezone    = timezone,
        probes  = parse_probes(data.get('probes', None), where)
    )


def parse_probes(probes, where = None):
    """
        Validates the `probes` of a scenario : a list of `{test, label, kind, ...}` (`PROBE_TESTS` : the
        required / optional fields of each test, its default `kind`), the regexes (`match`, `unless`,
        `expected`) compiled once to fail at load time. `cards` : a name or a list of names ; `allowed`
        : a list of ISO days. Returns the normalized probes (`kind` resolved, `cards` a list)
    """
    if probes is None: return []
    if not isinstance(probes, list):
        raise ValueError('Scenario {} : `probes` must be a list, got {!r}'.format(where, probes))

    result = []
    for i, probe in enumerate(probes):
        if not isinstance(probe, dict) or probe.get('test', None) not in PROBE_TESTS or not probe.get('label', None):
            raise ValueError('Scenario {} : probe #{} requires a `label` and a `test` in {} : {}'.format(
                where, i, tuple(PROBE_TESTS), probe
            ))
        required, optional, kind = PROBE_TESTS[probe['test']]
        unknown = set(probe) - set(required) - set(optional) - set(_PROBE_COMMON)
        missing = [key for key in required if probe.get(key, None) in (None, '', [])]
        if unknown or missing:
            raise ValueError('Scenario {} : probe #{} ({}) : unknown field(s) {} / missing field(s) {}'.format(
                where, i, probe['test'], sorted(unknown), missing
            ))
        probe = {'kind' : kind, ** probe}
        if probe['kind'] not in PROBE_KINDS:
            raise ValueError('Scenario {} : probe #{} : invalid `kind` {!r} (expected one of {})'.format(
                where, i, probe['kind'], PROBE_KINDS
            ))
        for key in _PROBE_REGEX_FIELDS:
            if key not in probe: continue
            try:
                re.compile(str(probe[key]))
            except re.error as e:
                raise ValueError('Scenario {} : probe #{} : invalid regex `{}` ({}) : {}'.format(where, i, key, e, probe[key]))
        if isinstance(probe.get('cards', None), str): probe['cards'] = [probe['cards']]
        if 'allowed' in probe: probe['allowed'] = [str(day) for day in probe['allowed']]
        if 'when' in probe: probe['when'] = str(probe['when'])
        result.append(probe)
    return result

def _parse_action(turn, where, session, index, *, directory = None):
    """ The action of a turn that is not a message (see `ScenarioSession.actions`) : `{kind, text, ...}`, `text` the
        line recorded for it """
    kinds = [key for key in _ACTION_KEYS if key in turn]
    if len(kinds) != 1:
        raise ValueError('Scenario {} : turn #{} of session #{} has several actions {}'.format(where, index, session, kinds))
    kind = kinds[0]
    unknown = set(turn) - set(_ACTION_FIELDS[kind])
    if unknown:
        raise ValueError('Scenario {} : turn #{} of session #{} ({}) : unknown field(s) {}'.format(
            where, index, session, kind, sorted(unknown)
        ))
    if kind == 'event':
        if not isinstance(turn['event'], str) or not turn['event']:
            raise ValueError('Scenario {} : the `event` of turn #{} of session #{} is a name'.format(where, index, session))
        by = turn.get('by', None)
        return {
            'kind' : 'event', 'event' : turn['event'], 'by' : str(by) if by is not None else None,
            'by_name' : turn.get('by_name', None), 'reason' : turn.get('reason', None),
            'text' : '[{}{}{}]'.format(turn['event'], ' : ' + str(turn.get('by_name', None) or by) if by else '',
                                       ' — ' + turn['reason'] if turn.get('reason', None) else '')
        }
    if kind == 'files':
        files = turn['files']
        if not isinstance(files, dict) or not isinstance(files.get('from', None), str) or set(files) - {'from', 'as'}:
            raise ValueError('Scenario {} : the `files` of turn #{} of session #{} are `{{from, as}}`'.format(where, index, session))
        path = os.path.normpath(os.path.join(directory, files['from'])) if directory else files['from']
        name = files.get('as', None) or os.path.basename(os.path.normpath(files['from']))
        return {'kind' : 'files', 'path' : path, 'as' : name, 'text' : '[files : {}/]'.format(name)}
    if turn['resume'] is not True:
        raise ValueError('Scenario {} : `resume` of turn #{} of session #{} is `true`'.format(where, index, session))
    return {'kind' : 'resume', 'text' : ''}

def _image_paths(value, where, session, index, *, directory = None):
    """ The absolute paths of the `image` of a turn (a path or a list of paths, relative to `directory`) : each an
        existing file """
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values or not all(isinstance(path, str) and path for path in values):
        raise ValueError('Scenario {} : the `image` of turn #{} of session #{} is a path or a list of paths'.format(where, index, session))
    paths = [os.path.normpath(os.path.join(directory, path)) if directory else path for path in values]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise ValueError('Scenario {} : the images of turn #{} of session #{} do not exist : {}'.format(where, index, session, missing))
    return paths

def _image_digests(data, directory = None):
    """ `{path : hash of its content}` of the images of the turns of `data` (the paths as written, the missing files
        left to the parsing of the turns) """
    digests = {}
    for sess in data.get('sessions', None) or ():
        for turn in (sess.get('turns', None) or ()) if isinstance(sess, dict) else ():
            value = turn.get('image', None) if isinstance(turn, dict) else None
            for path in ([value] if isinstance(value, str) else value if isinstance(value, list) else ()):
                if not isinstance(path, str): continue
                full = os.path.normpath(os.path.join(directory, path)) if directory else path
                if os.path.isfile(full) and path not in digests:
                    with open(full, 'rb') as file: digests[path] = hashlib.sha256(file.read()).hexdigest()
    return digests

def _room_audiences(sessions):
    """ The audience of each room without one (see `ScenarioSession`) : the authors of every session of its conversation,
        in order (`None` : the user of the target) """
    members = {}
    for sess in sessions:
        people = members.setdefault(sess.conversation, [])
        for i in range(len(sess.turns)):
            person = sess.speaker_id(i) or sess.speaker(i) or sess.user
            if person not in people: people.append(person)
    for sess in sessions:
        if sess.audience is None and sess.kind == 'group': sess.audience = list(members[sess.conversation])

def parse_state(state, where = None, *, directory = None):
    """
        Validates / normalizes the initial `state` of a scenario (`{kind : data}`, the kinds in
        `_STATE_KEYS`) : a malformed state fails at load time, not in the middle of a run.
            - cards     : `[{name, kind, description, content, aliases, updated}]` (`name` required,
                          `content` stripped, `aliases` a list)
            - agenda    : `[{when, text, until, id}]` (`when` / `text` required, `id` default `A{n}`)
            - shared    : `{layer : [cards]}`, the cards of the shared layers of the agent (as `cards`)
            - tools     : the configured tools of the target the scenario enables (e.g. a tool opening an inner
                          conversation) : a name, or `{tool : name, ** kwargs}` (its configured spec, `kwargs` over it :
                          e.g. the targets of a tool publishing, replaced by targets without network)
            - skills    : `{folder, names}`, the skills of the agent : the skills `names` (default : all of them, `[]` :
                          none) of `folder` (a folder of skills, relative to `directory`), resolved as `{folder,
                          names, versions, path}` (`versions` : the version of each skill, `path` : the absolute
                          folder, out of the hash of the scenario)
        The dates (`updated`, `when`, `until`) are kept as ISO strings at their precision : the
        memory reads them in the time zone of the scenario.

        `include` names a shared state file (YAML, relative to `directory` : the one of the scenario
        file — a `_`-prefixed directory is never loaded as a scenario) giving the base `cards` /
        `agenda` : the inline cards are added to it, or replace a base card of the same `name`, the
        inline agenda entries are appended. One level only (an included file includes nothing)
    """
    if not state: return {}
    keys = _STATE_KEYS + (_SHARED_KEY, _SKILLS_KEY, _TOOLS_KEY, 'include')
    if not isinstance(state, dict) or set(state) - set(keys):
        raise ValueError('Scenario {} : `state` must be a mapping with keys in {}, got {}'.format(
            where, keys, state if not isinstance(state, dict) else sorted(state)
        ))

    cards, agenda = _state_lists(state, where)
    if state.get('include', None):
        base_cards, base_agenda = _state_lists(_load_state(state['include'], where, directory), where)
        # an inline card replaces the base card of the same name (at its place), or is added
        inline  = {card.get('name', None) : card for card in cards if isinstance(card, dict)}
        names   = [card.get('name', None) if isinstance(card, dict) else None for card in base_cards]
        cards   = [inline.get(name, card) if name is not None else card for name, card in zip(names, base_cards)] + [
            card for card in cards if not isinstance(card, dict) or card.get('name', None) not in names
        ]
        agenda  = base_agenda + agenda

    result = {}
    if state.get(_SKILLS_KEY, None) is not None:
        result[_SKILLS_KEY] = _parse_skills(state[_SKILLS_KEY], where, directory)
    tools = state.get(_TOOLS_KEY, None)
    if tools is not None:
        if not isinstance(tools, list) or not all(
            (isinstance(spec, str) and spec) or (isinstance(spec, dict) and isinstance(spec.get('tool', None), str) and spec['tool'])
            for spec in tools
        ):
            raise ValueError('Scenario {} : `state.tools` must be a list of names or `{{tool : name, ...}}`, got {!r}'.format(where, tools))
        result[_TOOLS_KEY] = [dict(spec) if isinstance(spec, dict) else spec for spec in tools]
    shared = state.get(_SHARED_KEY, None) or {}
    if not isinstance(shared, dict) or not all(isinstance(v, (list, tuple)) for v in shared.values()):
        raise ValueError('Scenario {} : `state.shared` must be `{{layer : [cards]}}`, got {!r}'.format(where, shared))
    if shared:
        result[_SHARED_KEY] = {str(layer) : [_parse_card(card, where) for card in layer_cards] for layer, layer_cards in shared.items()}
    if cards:
        result['cards'] = [_parse_card(card, where) for card in cards]
        names = [card['name'] for card in result['cards']]
        if len(set(names)) != len(names):
            raise ValueError('Scenario {} : duplicate card names in `state.cards` : {}'.format(
                where, sorted({name for name in names if names.count(name) > 1})
            ))
    if agenda:
        result['agenda'] = [_parse_agenda_entry(entry, i, where) for i, entry in enumerate(agenda)]
        # an entry without `id` : the first free `A{n}` from its rank on (as `CardStore.seed`) ; an explicit
        # id given twice is an error (one of the entries would be lost at the seed)
        explicit = [entry.get('id', None) if isinstance(entry, dict) else None for entry in agenda]
        taken    = [str(entry_id) for entry_id in explicit if entry_id]
        if len(set(taken)) != len(taken):
            raise ValueError('Scenario {} : duplicate ids in `state.agenda` : {}'.format(
                where, sorted({i for i in taken if taken.count(i) > 1})
            ))
        taken = set(taken)
        for entry, entry_id in zip(result['agenda'], explicit):
            if entry_id: continue
            n = int(entry['id'][1:])
            while 'A{}'.format(n) in taken: n += 1
            entry['id'] = 'A{}'.format(n)
            taken.add(entry['id'])
    return result


def load_scenario(filename, *, scenario_id = None, lang = None):
    return parse_scenario(load_data(filename), filename = filename, scenario_id = scenario_id, lang = lang)


def suite_hash(items):
    """ Order-independent digest of a set of scenarios — `Scenario`s or played
        `ScenarioRecord`s (their scenario hashes, sorted) """
    return hash_text(canonical_json(sorted(
        item.hash if isinstance(item, Scenario) else item.scenario_hash for item in items
    )))


def _resolve(data, key, derived, where):
    """ The `key` value of a scenario : the `derived` one (file location) and the declared
        one (`data[key]`) must agree when both are given """
    declared = data.get(key, None)
    if derived is not None and declared is not None and declared != derived:
        raise ValueError('Scenario {} : declared `{}` {!r} conflicts with {!r} (derived from its location)'.format(
            where, key, declared, derived
        ))
    return derived if derived is not None else declared


def _to_timestamp(value, where, tz = None):
    """ Normalizes a scenario time (number / `datetime` / ISO string) to a float timestamp, a
        naive date being read in the time zone `tz` (`None` = the machine's) """
    if isinstance(value, (int, float)):     return float(value)
    if isinstance(value, str):
        try:
            value = datetime.datetime.fromisoformat(value)
        except ValueError:
            raise ValueError('Scenario {} : unsupported time format : {}'.format(where, value)) from None
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        value = datetime.datetime(value.year, value.month, value.day)
    if isinstance(value, datetime.datetime): return to_timestamp(value, tz)
    raise ValueError('Scenario {} : unsupported time format : {}'.format(where, value))

def _load_state(filename, where, directory = None):
    """ The base state of an `include` (a mapping of `_STATE_KEYS`, nothing included) """
    path = os.path.join(directory, filename) if directory and not os.path.isabs(filename) else filename
    if not os.path.isfile(path):
        raise ValueError('Scenario {} : the included state file {} does not exist'.format(where, path))

    base = load_data(path) or {}
    if not isinstance(base, dict) or set(base) - set(_STATE_KEYS):
        raise ValueError('Scenario {} : the included state {} must be a mapping with keys in {}, got {}'.format(
            where, path, _STATE_KEYS, base if not isinstance(base, dict) else sorted(base)
        ))
    return base

def _parse_skills(skills, where, directory = None):
    """ The skills of a state (see `parse_state`) : each skill named must be a folder of `folder` holding a
        `SKILL.md` """
    from ..tools.skills import MANIFEST, SkillError, check_name, content_version, skill_names

    if isinstance(skills, str): skills = {'folder' : skills}
    if not isinstance(skills, dict) or not isinstance(skills.get('folder', None), str) or set(skills) - set(_SKILLS_FIELDS):
        raise ValueError('Scenario {} : `state.skills` must be `{{folder, names}}`, got {!r}'.format(where, skills))
    folder = skills['folder']
    path   = os.path.abspath(os.path.join(directory, folder) if directory and not os.path.isabs(folder) else folder)
    if not os.path.isdir(path):
        raise ValueError('Scenario {} : the folder of skills {} does not exist'.format(where, path))

    names = skills.get('names', None)
    if names is None: names = skill_names(path)
    if not isinstance(names, (list, tuple)) or len(set(names)) != len(names):
        raise ValueError('Scenario {} : `state.skills.names` must be a list of distinct names, got {!r}'.format(where, names))
    for name in names:
        try:
            check_name(name)
        except SkillError as e:
            raise ValueError('Scenario {} : `state.skills` : {}'.format(where, e)) from None
        if not os.path.isfile(os.path.join(path, name, MANIFEST)):
            raise ValueError('Scenario {} : the skill {} has no {} in {}'.format(where, name, MANIFEST, path))
    return {
        'folder' : folder, 'names' : list(names), 'versions' : {name : content_version(os.path.join(path, name)) for name in names},
        'path' : path
    }

def _hashed_state(state):
    """ The state as the hash of the scenario covers it : the skills by their versions, never their absolute folder """
    if _SKILLS_KEY not in state: return state
    return {** state, _SKILLS_KEY : {k : v for k, v in state[_SKILLS_KEY].items() if k != 'path'}}

def _state_lists(state, where):
    """ The `cards` / `agenda` lists of a (raw) state """
    lists = []
    for key in _STATE_KEYS:
        value = state.get(key, None) or []
        if not isinstance(value, (list, tuple)):
            raise ValueError('Scenario {} : `state.{}` must be a list, got {!r}'.format(where, key, value))
        lists.append(list(value))
    return lists

def _parse_card(card, where):
    """ A seeded card, normalized (see `parse_state`) """
    if not isinstance(card, dict) or not isinstance(card.get('name', None), str) or not card['name'].strip():
        raise ValueError('Scenario {} : a card of `state.cards` requires a `name` : {}'.format(where, card))
    if set(card) - set(_CARD_FIELDS):
        raise ValueError('Scenario {} : card {} : unknown fields {} (expected {})'.format(
            where, card['name'], sorted(set(card) - set(_CARD_FIELDS)), _CARD_FIELDS
        ))
    for key in ('kind', 'description', 'content'):
        if card.get(key, None) is not None and not isinstance(card[key], str):
            raise ValueError('Scenario {} : card {} : `{}` must be a string'.format(where, card['name'], key))

    aliases = card.get('aliases', None) or []
    if isinstance(aliases, str): aliases = [aliases]
    if not isinstance(aliases, (list, tuple)) or not all(isinstance(alias, str) for alias in aliases):
        raise ValueError('Scenario {} : card {} : `aliases` must be a list of strings'.format(where, card['name']))

    result = {k : card[k] for k in _CARD_FIELDS if card.get(k, None) is not None}
    result.update({'name' : card['name'].strip(), 'content' : (card.get('content', None) or '').strip(), 'aliases' : list(aliases)})
    if 'updated' in result:
        result['updated'] = _to_iso_date(result['updated'], where, 'card {} : `updated`'.format(result['name']))
    return result

def _parse_agenda_entry(entry, index, where):
    """ A seeded agenda entry, normalized (see `parse_state`) """
    if not isinstance(entry, dict) or entry.get('when', None) is None or not isinstance(entry.get('text', None), str):
        raise ValueError('Scenario {} : an entry of `state.agenda` requires `when` and `text` : {}'.format(where, entry))
    if set(entry) - set(_AGENDA_FIELDS):
        raise ValueError('Scenario {} : agenda entry #{} : unknown fields {} (expected {})'.format(
            where, index, sorted(set(entry) - set(_AGENDA_FIELDS)), _AGENDA_FIELDS
        ))

    result = {
        'id'    : str(entry.get('id', None) or 'A{}'.format(index + 1)),
        'when'  : _to_iso_date(entry['when'], where, 'agenda entry #{} : `when`'.format(index)),
        'text'  : entry['text'].strip()
    }
    if entry.get('until', None) is not None:
        result['until'] = _to_iso_date(entry['until'], where, 'agenda entry #{} : `until`'.format(index))
    return result

def _to_iso_date(value, where, what):
    """ A state date as an ISO string at its precision (a YAML date / datetime converted, a string
        checked) : `2026-03-22`, `2026-03`, `2026-10-21T14:30` """
    if isinstance(value, datetime.datetime) and value.tzinfo is None:
        value = value.strftime('%Y-%m-%dT%H:%M' if not value.second else '%Y-%m-%dT%H:%M:%S')
    elif isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        value = value.isoformat()
    elif isinstance(value, int) and not isinstance(value, bool):
        value = str(value)  # a year (`2026` is an int in YAML)

    if isinstance(value, str):
        try:
            # the formats of the memories, at their precision (`models.nlu.dates.parse_iso`)
            parse_iso(value)
            return value.strip()
        except ValueError:
            pass
    raise ValueError('Scenario {} : {} must be a naive ISO date (e.g. `2026-03-22`, `2026-03`), got {!r}'.format(
        where, what, value
    ))

def _get_tz(timezone, where):
    """ The `tzinfo` of a scenario `timezone` (an IANA name), `None` kept """
    if timezone is None: return None
    try:
        return get_timezone(timezone)
    except Exception:
        raise ValueError('Scenario {} : unknown `timezone` {!r}'.format(where, timezone)) from None
