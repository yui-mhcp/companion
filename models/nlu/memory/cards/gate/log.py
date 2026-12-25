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
    `GateLog` : the decisions of the gate on the cards and the lines of a conversation — in the folder of its store
    (`{conv_dir}/memory/cards/gate/data.jsonl`) : the text of a line of a conversation never leaves it, even for a
    decision « private ». One instance per store (`GateLog.open(store)`, an in-memory store : an in-memory log).

    The records (`kind`), each one a unit of the gate (`id` = its unit : `gate:{session}`, then `gate:{session}#{n}`) :
        - `cards`   : the levels of the cards (`cards` : `{name, digest, layer, stage, reason}`, `digest` the digest of
          their description, `layer` `None` : private — the card is **sealed** with its descendants ; `stage` :
          `filter`, `llm`, or `unsure` : private for the session of the record only, asked again at the next one) ;
        - `pass`    : the statuses of the lines (`decisions` : `{key, card, line, layer, stage, reason, previous,
          replaces, confirm}`, `layer` `None` : private ; `stage` : `filter`, `sealed`, `llm`, `unsure` ; `previous` : the
          status of the line before the conversation changed it, `replaces` : the key of the line of a layer it replaces,
          `confirm` : `pending` when its status changes — applied after its confirmation), the answer of each question
          (`answers` : `{ref, answer, parsed, allowed}`), the overrides resolved (`resolved`), the new descriptions of the
          cards of the layers copied (`described` : `{card, layer, description, digest}`) ;
        - `confirm` : the confirmations of the changes of status (`confirmations` : `{key, kind, answer, card, line,
          layer, replaces, version}`, `kind` : `line` — a decision of a pass —, `hide` — a line of a layer the
          conversation deleted, `key` its override key —, or `seal` — a line of a layer whose card no longer reaches
          it, `key` its withdrawal, `{override key}#{card}@{digest}`), the overrides resolved (`resolved`) or kept
          (`kept`) ;
        - `retract` : a line back in the conversation (`id` = `retract:{key}@{t}`) : decided private ;
        - `admin`   : an admin's share of a line into a layer (`id` = `share:{line key}@{t}`, see
          `admin.share_line`) : `decisions` (stage `admin`, `moved` : the key of the line of another layer it moved,
          `None` : a line of the conversation), the decisions waiting for their confirmation it answers (`confirmations`,
          answered no : the admin's decision prevails). Never replayed by the gate : the share is applied by the admin.
    Each one with `dry_run` (decided, never applied : the decisions of a dry run count only for a dry run) and its task
    (model, prompt version, latency, tokens).

    A line is known by the digest of its normalized form (`line_key`) : a line moved to another card is the same line.
"""

import os
import threading

from ...utils import get_memory_log, text_hash
from ..themes import normalize

GATE_DIR    = 'gate'

# `record['kind']`
PASS        = 'pass'
CARDS       = 'cards'
CONFIRM     = 'confirm'
RETRACT     = 'retract'
ADMIN       = 'admin'

# the status of a private line, the stage of a doubt, a decision waiting for its confirmation
PRIVATE     = 'private'
UNSURE      = 'unsure'
PENDING     = 'pending'

_logs       = {}
_logs_lock  = threading.Lock()

def line_key(line):
    """ The identity of a line for the gate : the digest of its normalized form """
    return text_hash(normalize(line))

def description_digest(description):
    """ The identity of the description of a card for its level """
    return text_hash(description or '')

class GateLog:
    def __init__(self, path = None):
        self.path   = path
        self.lock   = threading.RLock()
        self.log    = get_memory_log(path)

    def __len__(self):
        return len(self.log)

    def __repr__(self):
        return '<GateLog records={}>'.format(len(self.log))

    def records(self, *, dry_run = None, kind = None):
        """ The records (copies), those counting for `dry_run` (`None` : all), of `kind` (`None` : all) """
        with self.lock: records = [dict(record) for record in self.log]
        if dry_run is not None: records = [r for r in records if dry_run or not r.get('dry_run', False)]
        if kind is not None: records = [r for r in records if r.get('kind', PASS) == kind]
        return records

    def get(self, unit):
        with self.lock: return dict(self.log[unit]) if unit in self.log else None

    def decided(self, *, dry_run = False):
        """ `(lines, hides)` : the keys of the lines decided and the overrides decided (`{key}@{version}`) """
        lines, hides = set(), set()
        for record in self.records(dry_run = dry_run):
            for decision in record.get('decisions', ()): lines.add(decision['key'])
            hides.update(record.get('kept', ()))
            hides.update(record.get('resolved', ()))
        return lines, hides

    def described(self, *, dry_run = False):
        """ `{(layer, card, digest)}` : the descriptions of the cards of the layers copied """
        return {
            (item['layer'], item['card'], item['digest'])
            for record in self.records(dry_run = dry_run, kind = PASS) for item in record.get('described', ())
        }

    def confirmations(self, *, dry_run = False):
        """ `{key : answer}` of the confirmations (the last one of a key), those an admin's share answered included """
        answers = {}
        for record in self.records(dry_run = dry_run):
            if record.get('kind', PASS) not in (CONFIRM, ADMIN): continue
            for item in record.get('confirmations', ()): answers[item['key']] = item['answer']
        return answers

    def statuses(self, *, dry_run = False):
        """ `{line key : layer | PRIVATE}` : the status of each line decided — a change waiting for its confirmation, or
            refused, is private """
        answers, statuses = self.confirmations(dry_run = dry_run), {}
        for record in self.records(dry_run = dry_run):
            for decision in record.get('decisions', ()):
                layer = decision.get('layer', None)
                if decision.get('confirm', None) == PENDING and not answers.get(decision['key'], False): layer = None
                statuses[decision['key']] = layer or PRIVATE
        return statuses

    def pending(self, *, dry_run = False):
        """ The decisions of lines waiting for their confirmation (in order) """
        answers = self.confirmations(dry_run = dry_run)
        return [
            dict(decision, session = record.get('session', None))
            for record in self.records(dry_run = dry_run, kind = PASS) for decision in record.get('decisions', ())
            if decision.get('confirm', None) == PENDING and decision['key'] not in answers
        ]

    def cards(self, *, dry_run = False, session = None):
        """ `{(name, digest) : layer | None}` : the levels of the cards (`None` : private) — a doubt (`unsure`) counts
            for its session only """
        levels = {}
        for record in self.records(dry_run = dry_run, kind = CARDS):
            for card in record.get('cards', ()):
                if card.get('stage', None) == UNSURE and (session is None or record.get('session', None) != str(session)):
                    continue
                levels[(card['name'], card['digest'])] = card.get('layer', None)
        return levels

    def append(self, record):
        with self.lock:
            self.log.append([record])
            self.save()

    def save(self):
        with self.lock: self.log.save_data()

    @classmethod
    def open(cls, store):
        """ The log of the store `store` (one instance per directory of store), a new in-memory one for an in-memory store """
        if store.path is None: return cls(None)
        key = os.path.abspath(store.path)
        with _logs_lock:
            if key not in _logs: _logs[key] = cls(os.path.join(store.path, GATE_DIR))
            return _logs[key]

    @classmethod
    def release_store(cls, store):
        if store.path is None: return
        with _logs_lock:
            log = _logs.pop(os.path.abspath(store.path), None)
        if log is not None: log.save()
