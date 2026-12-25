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
    The reading of the streamed requests of the LLM sub-process (`StreamRequestManager`), and their split into speakable
    segments.

    A request streams items `{type, content}` : an `output` (the **cumulated** text, or `END_OF_STREAM` at the end of a
    generation), an `event` of the turn (`Turn.notify`), or a `status` (`finished` : `END_OF_REQUEST`).
"""

import inspect
import logging

from utils.text import split_sentences, split_text

logger = logging.getLogger(__name__)

END_OF_STREAM   = None
END_OF_REQUEST  = inspect._empty
# what `latest_output` read when only events came (never `END_OF_STREAM`, which is `None`)
ONLY_EVENTS     = object()

# the bounds of a speakable segment (see `get_new_text`)
MIN_LLM_TEXT_LENGTH = 15
MAX_LLM_TEXT_LENGTH = 150

def latest_output(request_manager, request_id, out = None):
    """
        Read the next item of the request `request_id` (`out` : already read, else blocking), then drain every item
        already available, keeping the latest text only (a cumulated stream is drop-safe) and every event, in order

        Return :
            - out   : the last item read that is not an event : the latest text (a `str`), `END_OF_STREAM` /
                      `END_OF_REQUEST`, another status (its `dict`), or `ONLY_EVENTS` when only events were read
            - text  : the latest text read (`None` : none)
            - before / after    : the events read before / after this text (all of them in `after` without text)
    """
    import queue

    if out is None:
        out = request_manager.get(request_id)

    last, text, events, n_before = ONLY_EVENTS, None, [], 0
    while True:
        if out['type'] == 'event':
            events.append(out['content'])
        elif out['type'] == 'output' and isinstance(out['content'], str):
            last = text = out['content']
            n_before = len(events)
        else:
            if out['type'] == 'output':
                last = out['content']
            elif out['type'] == 'status':
                last = END_OF_REQUEST if out['content'] == 'finished' else out
            else:
                logger.info('Got output of type {}, skipping it.'.format(out['type']))
                last = out
            break

        try:
            out = request_manager.get_nowait(request_id)
        except queue.Empty:
            break

    return last, text, events[: n_before], events[n_before :]

async def dispatch_events(on_event, events, request_id):
    """ Await `on_event` with each of `events` : a failure is logged, never raised """
    if on_event is None: return
    for event in events:
        try:
            await on_event(event)
        except Exception as e:
            logger.error('The event {} of request {} could not be handled : {}'.format(event, request_id, e))

def get_new_text(text, emitted, *, final = False, min_length = MIN_LLM_TEXT_LENGTH, max_length = MAX_LLM_TEXT_LENGTH):
    """
        The next speakable segment of the cumulated generation `text`, after the segments already `emitted`

        Arguments :
            - text  : the cumulated text generated so far
            - emitted   : the segments already emitted, in order (read-only : the caller appends a segment once its
                          consumer succeeded, so that a failed emission is tried again)
            - final : whether the generation is over (its last sentence is then complete)
            - min_length / max_length   : the bounds of the segment
        Return :
            - segment   : the text to emit, or `None` when nothing is emittable yet
    """
    if not text: return None

    new_text = text
    for emit in emitted:
        if not new_text.startswith(emit):
            logger.warning('Something is wrong:\n- Emit : {}\n- Text : {}...'.format(emit, new_text[: len(emit) + 10]))
            if emit in new_text:
                new_text = new_text[new_text.index(emit) + len(emit) :].lstrip()
        else:
            new_text = new_text[len(emit) :].lstrip()

    if not final:
        if len(new_text) < min_length: return None

        # the last sentence may be unfinished
        new_text = ''.join(split_sentences(new_text)[:-1])

        if len(new_text) < min_length:
            return None
        elif len(new_text) > max_length:
            new_text = split_text(new_text, max_length)[0]
    elif not any(c.isalnum() for c in new_text):
        return None

    return new_text or None

def log_result(result, request_id = None):
    """ Log the prompt and the prediction of a request `result` (debug only) : an aborted one has no prompt """
    if not result or not result.get('prompt', None) or not logger.isEnabledFor(logging.DEBUG): return
    logger.debug('Request {}\nInput ({} tokens) :\n{}\nResult :\n{}'.format(
        request_id, len(result['input_tokens']), result['prompt'], result['predicted']
    ))
