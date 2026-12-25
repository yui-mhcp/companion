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
    The **connectors** : the clients of the external services (Bluesky, GitHub…), one folder per service. A connector is
    a library, never a tool of the model : the tools reach it to act (outgoing, e.g. the target of a post), the platforms
    of the bots to listen (incoming, e.g. the notifications of an account).

    A connector imports `utils` only, receives its credentials as arguments (never a file of secrets) and plain data
    (never an object of a tool) : the tool translates. Its client library is imported lazily (where it is used).
"""
