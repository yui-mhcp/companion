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
    `LLMFeature` : the LLM of a bot, and its collaborators — `tables` (the people and the channels its agent knows),
    `sessions` (its conversations read from the disk), `admin` (the reads of the administration of its memory),
    `streaming` (the reading of its streamed requests), `config` (its configuration). Only `feature` imports the others.
"""

from .feature import LLMFeature
