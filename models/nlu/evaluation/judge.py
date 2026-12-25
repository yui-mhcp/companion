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

import re
import logging

from typing import Any
from dataclasses import dataclass, field

from utils import load_data

from ..turn import hash_text
from .scenario import canonical_json

logger = logging.getLogger(__name__)

# The judge is a measurement instrument : its generation must be as deterministic as the
# runtime allows. `max_new_tokens` bounds the free-form analysis (the `stop_condition`
# normally fires long before)
DEFAULT_GEN_PARAMS  = {'max_new_tokens' : 1024}

# Version of the judging *protocol* — what the code (not the config) contributes to the
# measurement : prompt building (no task template, injected `now`), verdict parsing and the
# `stop_condition` derived from it. Part of `judge_id` : **bump it** whenever one of them
# changes, so that scorecards produced before / after refuse to be compared.
#   1 : initial version
#   2 : raw axis prompt (`_add_prompts = False`), anchored `now`, markdown-tolerant parsing
JUDGE_PROTOCOL_VERSION  = 2

# Markdown decoration a judge may wrap around the verdict line (`**Verdict:** maintained`,
# `Verdict: **maintained**`, `Score: `4``, ...) : whitespace, emphasis and code markers
_DECORATION = r'[\s*_`]*'


@dataclass
class Verdict:
    """ One judge decision, fully logged (analysis + raw output) for audit / replay and as a
        future human-annotation candidate """
    scenario_id     : str
    evaluation_id   : str
    axis    : str

    value   : Any   = None  # canonical label (classifier) or `int` score (rubric) ; `None` if unparsed
    expected    : Any   = None  # optional gold label carried by the evaluation (`params.expected`)
    justification   : str   = field(default = None, repr = False)
    raw     : str   = field(default = None, repr = False)
    parsed  : bool  = False
    # digest of the full judge input (axis prompt, `now`, output contract) : audit trail
    prompt_hash : str   = field(default = None, repr = False)
    # the scenario tags (copied from the record) : the `by_tag` breakdown of the aggregates
    # (e.g. the LongMemEval question types)
    tags    : list  = field(default_factory = list, repr = False)


class Judge:
    """
        Frozen LLM judge — the measurement instrument of the behavioral tiers. It is **not**
        a swappable role of the measured run : it stays pinned during a benchmark, and
        `judge_id` (digest of its full config) is embedded in every scorecard so that
        comparing scorecards produced by different judges *fails loudly* (see `scorecard.compare`).

        The judge answers in a plain-markdown format — a free-form analysis, then a final
        `Verdict: <label>` / `Score: <n>` line (see `axes`) : no JSON constraint distracting
        the judge, the analysis-first order preserves the CoT effect, and a regex
        `stop_condition` (supported by the TRT-LLM runtimes, checked — not assumed — here)
        cuts the generation right after the label.

        `model` is a name (resolved lazily via `models.get_pretrained`), a **remote model
        config** (`dict` with `type: api`, see `models.nlu.remote_llm.RemoteLLM` — e.g. the
        `gpt-4o` judge of the official LongMemEval protocol) or any instance exposing the
        `BaseLLM.infer` signature — in which case its `name` is what `judge_id` digests.

        The judge prompt is **exactly** the axis prompt : no task template (system prompt,
        personality, ...) is added (`_add_prompts = False`), whatever the model `lang`, so
        nothing outside `judge_id` / `axis_prompt_hashes` can move the measurement. An axis
        may carry its own output contract (`Axis.parse_verdict` / `verdict_pattern` /
        `gen_params`, e.g. an external benchmark's official protocol) : `evaluate(axis = ...)`
        then applies it instead of the default `Verdict:` / `Score:` one.
    """

    def __init__(self, model, ** gen_params):
        if isinstance(model, dict):
            from ..remote_llm import RemoteLLM

            model = RemoteLLM.from_config(model)

        self._model = model
        # resolved once : the lazy `model` property replaces `_model` by the instance
        self._model_name    = model if isinstance(model, str) else getattr(
            model, 'name', model.__class__.__name__
        )
        self.gen_params = {** DEFAULT_GEN_PARAMS, ** gen_params}

    @classmethod
    def from_config(cls, config, *, model = None):
        """
            Builds the judge from its frozen config (`dict` or YAML filename).

            `model` overrides the config `model` entry with an already-built instance (the
            `gen_params` still come from the config) : `judge_id` then digests the instance
            `name`, so its scorecards are never comparable with the configured judge's
        """
        if isinstance(config, str): config = load_data(config)
        return cls(
            config['model'] if model is None else model,
            ** (config.get('gen_params', None) or {})
        )

    @property
    def model(self):
        if isinstance(self._model, str):
            from models import get_pretrained

            self._model = get_pretrained(self._model)
        return self._model

    @property
    def model_name(self):
        return self._model_name

    @property
    def judge_id(self):
        """ Digest of the full judge config + protocol version — what "frozen" concretely means.
            A remote judge also digests its client config (endpoint, temperature, seed) """
        config = {
            'model' : self.model_name,
            'gen_params'    : self.gen_params,
            'protocol'  : JUDGE_PROTOCOL_VERSION
        }
        from ..remote_llm import RemoteLLM
        if isinstance(self._model, RemoteLLM):
            config['remote'] = self._model.get_config()
        return hash_text(canonical_json(config))

    def evaluate(self, prompt, *, labels = None, scale = None, now = None, axis = None):
        """
            Runs one judge call and parses its verdict.

            Exactly one of `labels` (classifier axis) / `scale` (rubric axis) is expected :
            they define the output contract, parsed by the default protocol (`parse_verdict`),
            unless `axis` is given — its `parse_verdict` / `verdict_pattern` / `gen_params`
            then define the contract (see `Axis`), `labels` / `scale` only digest it.
            `now` is the clock of the judge call (the chat template may render the date) :
            the scoring passes the anchored turn time, so the judge input is byte-identical
            from one scoring to the next. Returns a `dict` with the `Verdict` value fields
            (`value` / `justification` / `raw` / `parsed` / `prompt_hash`) — the caller owns
            the ids
        """
        if axis is not None:
            pattern = axis.verdict_pattern()
            parser  = axis.parse_verdict
            extra   = axis.gen_params or {}
        else:
            pattern = verdict_pattern(labels = labels, scale = scale)
            parser  = lambda raw: parse_verdict(raw, labels = labels, scale = scale)
            extra   = {}

        kwargs = {** self.gen_params, ** extra}
        # The judge prompt is self-contained : a fresh conversation per call, never persisted,
        # and no task template added on top of the axis prompt
        from ..conversations import Conversation
        kwargs.update({'conv' : Conversation(), 'save' : False, '_add_prompts' : False})
        if now is not None: kwargs['now'] = now

        # `stop_condition` is only honored by runtimes supporting it (TRT-LLM) : it is an
        # optimization, the parsing never relies on it
        if pattern is not None and getattr(getattr(self.model, 'model', None), 'supports_stop_condition', False):
            kwargs['stop_condition'] = lambda text: bool(pattern.search(text))

        output = self.model.infer(prompt, ** kwargs)

        result = parser(output.get('predicted', None) or '')
        result['prompt_hash'] = hash_text(canonical_json({
            'prompt' : prompt, 'now' : now,
            'labels' : list(labels) if labels else None, 'scale' : list(scale) if scale else None
        }))
        return result


def verdict_pattern(*, labels = None, scale = None):
    """
        Compiled regex matching the final verdict line (`Verdict: <label>` / `Score: <n>`),
        tolerating the markdown decoration judges commonly add around the key and the value
        (`**Verdict:** maintained`, `Verdict: **maintained**`, `**Score:** 4`, ...)
    """
    if (labels is None) == (scale is None):
        raise ValueError('Exactly one of `labels` / `scale` must be provided')

    if labels:
        return re.compile(
            r'Verdict' + _DECORATION + ':' + _DECORATION
            + '(' + '|'.join(re.escape(str(l)) for l in labels) + r')\b',
            re.IGNORECASE
        )
    return re.compile(r'Score' + _DECORATION + ':' + _DECORATION + r'(-?\d+)')


def parse_verdict(raw, *, labels = None, scale = None):
    """
        Parses a judge output : the **last** match wins (the analysis may quote labels, the
        concluding line is the verdict). An unparseable output — no match, or a score outside
        `scale` — yields `parsed = False`, never a silent value : unparsed verdicts are
        reported, not counted.
    """
    pattern = verdict_pattern(labels = labels, scale = scale)

    matches = list(pattern.finditer(raw))
    if not matches:
        return {'value' : None, 'justification' : None, 'raw' : raw, 'parsed' : False}

    match = matches[-1]
    # the opening decoration of the verdict line (`**` of `**Verdict:**`, heading marks) is
    # not part of the analysis
    justification = re.sub(r'[\s*_`#]+$', '', raw[:match.start()]).strip() or None

    if labels:
        matched = match.group(1).lower()
        value   = next(l for l in labels if str(l).lower() == matched)
    else:
        value = int(match.group(1))
        if scale and not (scale[0] <= value <= scale[1]):
            logger.warning('Judge score {} outside of scale {}'.format(value, scale))
            return {'value' : None, 'justification' : justification, 'raw' : raw, 'parsed' : False}

    return {'value' : value, 'justification' : justification, 'raw' : raw, 'parsed' : True}
