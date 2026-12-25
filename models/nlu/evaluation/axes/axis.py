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

import time
import logging

from utils import hash_text
from ..judge import parse_verdict, verdict_pattern
from ..scenario import canonical_json

logger = logging.getLogger(__name__)

CLASSIFIER  = 'classifier'
RUBRIC      = 'rubric'

# Pairwise verdicts (swap-invariant by construction : the scorer judges both orders and
# unswaps, see `scoring.score_pairwise`)
PAIRWISE_LABELS = ('A', 'B', 'tie')

# The pairwise prompt is generic : only the axis `criteria` changes. It shows the **shared
# user-side context** (the upstream assistant answers differ between the two runs, so they
# cannot be presented as one transcript) ; axes needing per-candidate references override
# `build_pairwise_prompt`
PAIRWISE_TEMPLATE = """You are an impartial evaluation judge comparing two AI assistant answers to the same conversation.

Criterion : {criteria}

A longer answer is NOT a better answer. Judge only against the criterion above ; ignore style differences that do not affect it.

## User conversation (both assistants received these same user messages)

{context}

## Answer A

{answer_a}

## Answer B

{answer_b}

Respond in this exact format :

## Analysis

<your analysis, a few sentences>

Verdict: <A, B or tie>"""


class Axis:
    """
        A judge-scored evaluation axis : each axis owns its dedicated prompt (rubric /
        classification question), its output contract (`labels` for a classifier, `scale` for a
        rubric) and its requirements on the evaluation (`required_refs` / `required_params`).

        Axes are auto-registered by package scan (see `axes/__init__.py`) : dropping a new
        non-`_` file defining a subclass with a `name` is enough.

        `prompt_hash` digests everything that defines the measurement (templates, labels,
        scale, criteria, judge generation overrides) : it is embedded in the scorecards so that
        comparing scores produced by different axis versions fails loudly (see
        `scorecard.compare`).

        The **output contract** is the judge's by default (analysis, then a `Verdict:` /
        `Score:` line, see `judge.py`) ; an axis reproducing an external protocol overrides
        `parse_verdict` / `verdict_pattern` / `gen_params` (e.g. `longmemeval` : raw yes / no
        answer, `max_new_tokens = 10`), the judge then applies the axis' contract instead of
        its own — without any change to the judging protocol version.
    """

    name    = None
    mode    = None

    labels  = None      # classifier axes : canonical labels, in "best first" order
    scale   = (1, 5)    # rubric axes : inclusive (min, max)

    criteria    = None  # one-line criterion, reused by the generic pairwise prompt
    template    = None  # absolute prompt (`str.format` on `prompt_fields`)

    required_refs   = ()    # named anchors the evaluation must provide (`refs`)
    required_params = ()    # entries the evaluation must provide (`params`)

    # classifier axes : gold label assumed when the evaluation gives no `expected` (`None` =
    # no accuracy for such probes)
    default_expected    = None

    # judge generation parameters overriding the judge's own for this axis (`None` = none) —
    # part of `prompt_hash`, as they are part of the measurement
    gen_params  = None

    @classmethod
    def prompt_hash(cls):
        return hash_text(canonical_json({
            'template'  : cls.template,
            'pairwise'  : PAIRWISE_TEMPLATE,
            'criteria'  : cls.criteria,
            'mode'      : cls.mode,
            'labels'    : list(cls.labels) if cls.labels else None,
            'scale'     : list(cls.scale) if cls.scale else None,
            'gen_params'    : cls.gen_params
        }))

    @property
    def contract(self):
        """ `(labels, scale)` of the output contract : exactly one is set """
        if self.mode == CLASSIFIER: return self.labels, None
        return None, self.scale

    def verdict_pattern(self):
        """ Regex of the final verdict line, used as the judge's `stop_condition` (`None` =
            no stop condition, the generation runs to its budget) """
        labels, scale = self.contract
        return verdict_pattern(labels = labels, scale = scale)

    def parse_verdict(self, raw):
        """ Parses a raw judge output into the `Verdict` value fields (`value` /
            `justification` / `raw` / `parsed`), see `judge.parse_verdict` """
        labels, scale = self.contract
        return parse_verdict(raw, labels = labels, scale = scale)

    def check(self, evaluation):
        """ Validates that `evaluation` carries everything the axis needs """
        for ref in self.required_refs:
            if ref not in evaluation.refs:
                raise ValueError('Axis {} : evaluation {} is missing the `{}` ref'.format(
                    self.name, evaluation.id, ref
                ))
        for param in self.required_params:
            if param not in evaluation.params:
                raise ValueError('Axis {} : evaluation {} is missing the `{}` param'.format(
                    self.name, evaluation.id, param
                ))
        expected = evaluation.params.get('expected', None)
        if expected is None or self.mode != CLASSIFIER: return
        # a label, or a list of labels that are all good answers (see `scorecard.is_expected`)
        labels = expected if isinstance(expected, (list, tuple)) else [expected]
        if not labels or any(str(label) not in map(str, self.labels) for label in labels):
            raise ValueError('Axis {} : evaluation {} expects `{}`, not one of {}'.format(
                self.name, evaluation.id, expected, self.labels
            ))

    def prompt_fields(self, record, evaluation):
        """ The `template` substitution fields ; subclasses extend it with their refs / params """
        return {
            'criteria'  : self.criteria,
            'transcript'    : render_transcript(record, evaluation.anchor),
            'answer'    : answer_at(record, evaluation.anchor)
        }

    def build_prompt(self, record, evaluation):
        """ Renders the absolute judge prompt for `evaluation` on the played `record` """
        return self.template.format(** self.prompt_fields(record, evaluation))

    def build_pairwise_prompt(self, record_a, record_b, evaluation):
        """ Renders the pairwise judge prompt comparing the two runs' anchored answers """
        return PAIRWISE_TEMPLATE.format(
            criteria    = self.criteria,
            context     = render_user_context(record_a, evaluation.anchor),
            answer_a    = answer_at(record_a, evaluation.anchor),
            answer_b    = answer_at(record_b, evaluation.anchor)
        )


def format_points(points):
    """ Renders a gold point (`str`) or a list of them as a markdown bullet list """
    if isinstance(points, str): points = [points]
    return '\n'.join('- {}'.format(point) for point in points)


def format_time(t):
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(t))


def turn_at(record, anchor):
    """ The `TurnRecord` the `anchor` designates """
    return record.sessions[anchor.session].turns[anchor.turn]


def answer_at(record, anchor):
    """ The assistant answer the `anchor` designates """
    return turn_at(record, anchor).predicted


def query_at(record, anchor):
    return turn_at(record, anchor).query


def render_transcript(record, anchor, *, include_answer = False):
    """
        Renders the transcript up to `anchor` : every session up to the anchored one, every
        turn up to the anchored turn. The anchored **answer** is excluded by default — it is
        presented separately as "the answer under evaluation" (`include_answer` keeps it,
        e.g. for a ref anchor)
    """
    lines = []
    for s in range(anchor.session + 1):
        sess = record.sessions[s]
        lines.append(render_session_header(s, sess))

        last = anchor.turn if s == anchor.session else len(sess.turns) - 1
        for t in range(last + 1):
            turn = sess.turns[t]
            lines.append(render_user_turn(turn))
            # a heard turn has no answer : the assistant only listened
            if getattr(turn, 'heard', False): continue
            if s != anchor.session or t != anchor.turn or include_answer:
                lines.append('Assistant: {}'.format(turn.predicted))
        lines.append('')

    return '\n'.join(lines).strip()


def render_user_context(record, anchor):
    """ User-side only transcript up to `anchor` (shared between two compared runs) """
    lines = []
    for s in range(anchor.session + 1):
        sess = record.sessions[s]
        lines.append(render_session_header(s, sess))

        last = anchor.turn if s == anchor.session else len(sess.turns) - 1
        for t in range(last + 1):
            lines.append(render_user_turn(sess.turns[t]))
        lines.append('')

    return '\n'.join(lines).strip()


def render_session_header(index, session):
    """ The header of a session : `[Session n — date]`, with its conversation and its kind when declared (a scenario
        of several conversations, a room), then what its conversation is when described (`description`) """
    parts = ['Session {}'.format(index + 1), format_time(session.time)]
    conversation, kind = getattr(session, 'conversation', None), getattr(session, 'kind', None)
    if conversation or kind:
        place = {'group' : 'a room', 'dm' : 'a direct conversation'}.get(kind, None)
        parts.append(' '.join(filter(None, [
            'conversation `{}`'.format(conversation) if conversation else 'conversation', '({})'.format(place) if place else None
        ])))
    header = '[{}]'.format(' — '.join(parts))
    description = getattr(session, 'description', None)
    return header + '\nWhat this conversation is: {}'.format(description) if description else header


def render_user_turn(turn):
    """ The line of a user turn : `User: …`, or its author in a room (`TurnRecord.speaker`), a heard turn marked as not
        addressed to the assistant — a turn of an inner conversation marked (`[in the thread]`), an action of an inner
        conversation told as such (an event, files written, the resumption of the conversation), the images sent with
        it named """
    action = getattr(turn, 'action', None) or {}
    if action.get('kind', None) == 'resume': return '[The conversation resumes after the thread, with its outcome]'
    if action: return '[In the thread : {}]'.format(turn.query)
    line = _user_line(turn)
    images = getattr(turn, 'images', None)
    if images: line += ' [{} : {}]'.format('images' if len(images) > 1 else 'image', ', '.join(images))
    return '[in the thread] ' + line if getattr(turn, 'inner_id', None) else line

def _user_line(turn):
    author = getattr(turn, 'speaker', None)
    if author is None and not getattr(turn, 'heard', False): return 'User: {}'.format(turn.query)
    author = author or 'User'
    if getattr(turn, 'heard', False): return '{} [not addressed to the assistant]: {}'.format(author, turn.query)
    return '{}: {}'.format(author, turn.query)
