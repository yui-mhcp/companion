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
    What the tools of the agent show (`models.nlu.tools.views` : `{title, summary, blocks}`) as the clients read it : their
    files by the id of their upload — a path of the server never reaches a client.
"""

import logging

from .document_manager import DocumentManager
from .events import DisplayEvent

logger = logging.getLogger(__name__)

# the event of a turn telling the view of a call (`DISPLAY_KEY` of `models.nlu.base_llm`, the same)
DISPLAY_KEY = 'display'

def display_event(exchange_id, event):
    """ The `DisplayEvent` of the event `event` of a turn of the exchange `exchange_id` (`{DISPLAY_KEY : {call_id, tool,
        display}}`), `None` : not a view, or nothing to show """
    if not isinstance(event, dict) or DISPLAY_KEY not in event: return None
    shown = call_display(event[DISPLAY_KEY])
    return DisplayEvent(exchange_id, ** shown) if shown is not None else None

def client_display(display):
    """ `display` (`{title, summary, blocks}`, `None` : nothing) as its clients read it : its media by the id of their
        upload (`client_media`), without `blocks` when there is nothing to show """
    if not isinstance(display, dict): return {'blocks' : []}
    blocks = [client_media(block) if block['type'] == 'media' else block for block in display['blocks']]
    return {** display, 'blocks' : [block for block in blocks if block is not None]}

def client_media(item):
    """ The file `item` (`{path, alt, …}`) by the id of its upload (`{id, kind, alt, …}`, served by the platform), `None`
        when it is not an upload (logged) : a path of the server never reaches a client """
    info = DocumentManager.upload_info(item.get('path', None)) if isinstance(item, dict) else None
    if info is None:
        logger.warning('[displays] A file shown to the clients is not an upload : left out')
        return None
    item = {key : value for key, value in item.items() if key != 'path'}
    return {** item, 'id' : info['id'], 'kind' : info['kind'], 'alt' : item.get('alt', None) or ''}

def call_display(record):
    """ The view a call showed (`record` : `{call_id, tool, display}`, an event of the turn or the metadata of its answer)
        as its clients read it, `None` when nothing is left to show """
    if not isinstance(record, dict): return None
    display = client_display(record.get('display', None))
    if not display['blocks']: return None
    return {'call_id' : record.get('call_id', None), 'tool' : record.get('tool', None), 'display' : display}
