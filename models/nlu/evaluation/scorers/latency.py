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

from .scorer import Scorer, iter_turns, summarize


class LatencyScorer(Scorer):
    """
        Per-turn generation latency (seconds), from the `Turn` surface — the budget metric the memory layers are held
        against. When the target records them, also :
            - `turn_time`   : the whole turn as its caller waits for it (the context, the tools and every pass)
            - `requests`    : what the runtime did (`surface['requests']`), the passes of the turns (`turns`) apart from the
              requests of the memories (`background`, those of the scripted turns and of the closes included), see
              `summarize_requests`
    """

    name    = 'latency'

    def score(self, artifact):
        turns = list(iter_turns(artifact))
        stats = summarize(turn.surface.get('latency', None) for turn in turns) or {}
        times = summarize(turn.surface.get('turn_time', None) for turn in turns)
        if times: stats['turn_time'] = times

        surfaces = [turn.surface for turn in iter_turns(artifact, include_scripted = True)]
        surfaces.extend(session.close_surface or {} for record in artifact for session in record.sessions)
        requests = [request for surface in surfaces for request in surface.get('requests', None) or []]
        groups   = {
            'turns'      : summarize_requests([request for request in requests if not request.get('background', False)]),
            'background' : summarize_requests([request for request in requests if request.get('background', False)])
        }
        groups   = {name : group for name, group in groups.items() if group}
        if groups: stats['requests'] = groups
        return stats


def summarize_requests(requests):
    """
        The aggregate of requests of the runtime (`None` : none) : their number `n`, the time to their `first_token` (from the
        call), their `queue` and `total` times (seconds), `prefill_speed` (the prompt tokens computed, those reused from the
        KV cache left out) and `decode_speed` (tokens per second, over all the requests), `cached_rate` (the share of the
        prompt tokens reused)
    """
    if not requests: return None

    first, computed, prefill, generated, decode = [], 0, 0., 0, 0.
    for request in requests:
        if request.get('prefill_s', None) is not None:
            first.append(sum(request.get(key, None) or 0. for key in (
                'host_prepare_s', 'submit_to_arrival_s', 'queue_s', 'prefill_s'
            )))
            computed += max(0, (request.get('n_prompt', None) or 0) - (request.get('n_cached', None) or 0))
            prefill  += request['prefill_s']
        # the time of the last token is unknown for a request aborted by its stop condition
        seconds = request.get('decode_s', None)
        if seconds is None: seconds = request.get('decode_until_done_s', None)
        if seconds and (request.get('n_output', None) or 0) > 1:
            generated += request['n_output'] - 1
            decode    += seconds

    prompt = sum(request.get('n_prompt', None) or 0 for request in requests)
    summary = {
        'n' : len(requests), 'first_token' : summarize(first),
        'queue' : summarize(request.get('queue_s', None) for request in requests),
        'total' : summarize(request.get('total_s', None) for request in requests),
        'prefill_speed' : computed / prefill if prefill else None,
        'decode_speed'  : generated / decode if decode else None,
        'cached_rate'   : sum(request.get('n_cached', None) or 0 for request in requests) / prompt if prompt else None
    }
    return {key : value for key, value in summary.items() if value is not None}
