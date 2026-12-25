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
    The **writer face** of the memory cards : the writing passes (background LLM tasks consolidating a unit) :
        - `writer.py`   : `CardWriter`, a writing pass (its scope, its context, one `infer` whose tool loop is the
          review loop), `WriteResult`, `pass_key`
        - `toolkit.py`  : `CardToolkit`, the tools of a pass as one `Toolkit` (the working copy, the review loop)
        - `review.py`   : the review loop (`Round`, the output of a block, its checks, the stop rule)
        - `prompts.py`  : the texts of the writer, the displayed names of the cards
        - `lens.py`     : `CardLens`, a pass reading the units of the main pass again
        - `face.py`     : `CardMemoryWriter`, the face of the `cards` memory
    The operations themselves are the `tools/` of the package.
"""

from .writer import pass_key
