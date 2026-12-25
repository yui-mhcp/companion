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
    Logits processors of the generation : objects called by the runtime at every step of a request, on the logits of
    its next token (the TensorRT-LLM LLM API `LogitsProcessor` protocol : `(req_id, logits, token_ids, stream_ptr,
    client_id)`, the logits modified in place). They are pickled to the worker of the engine : plain data and numpy
    arrays only, a module importable from the root of the project.

        repetition_guard    `RepetitionGuard` : a DRY penalty on the runs and the paragraph openings of the earlier
                            answers the prompt shows (`BaseLLM.infer(repetition_guard = ...)`)
"""

from .repetition_guard import RepetitionGuard, guard_tokens
