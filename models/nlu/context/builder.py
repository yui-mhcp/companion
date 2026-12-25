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

import os
import logging
import collections

from loggers import Timer, timer
from ..conversations import SESSION
from .selectors import select_items

logger = logging.getLogger(__name__)

_inf = float('inf')
MIN_LENGTH_THRESHOLD = 10

# the `None` entries are the slots of the memories' selectors (`models.nlu.memory`) : a
# `{key}_selector` override keeps the position of its key, so the order of the selection (and of
# the budget consumption) does not depend on the order of the memory configuration. The frozen
# sections of the `cards` memory come first (they are never cut by the budget : their bytes stay
# stable) ; the `agenda` block and the prefetched `cards` of the `cards` memory come before the
# `episodic` memory, which comes last : it de-duplicates its items against everything
# selected before it (`selected`). A `None` selector is skipped (memory off : baseline unchanged)
_default_selectors  = collections.OrderedDict([
    ('pinned_cards',    None),
    ('memory_index',    None),
    ('messages',        {'name' : 'last_messages', 'max_messages' : 5}),
    ('paragraphs',      {'name' : 'first', 'max_items' : 5}),
    ('working_memory',  None),
    ('state',           None),
    ('summaries',       None),
    ('agenda',          None),
    ('cards',           None),
    ('episodic',        None)
])

@timer
def get_context(conv,
                session,
                query,
                *,

                selectors   = None,
                max_length  = None,
                measure     = None,
                exclude     = None,
                return_length   = False,

                documents   = None,
                attachments = None,

                ** kwargs
               ):
    """
        Builds the prompt context by running one item selector per key (`selectors`), each
        consuming a part of the `max_length` token budget.

        Arguments :
            - conv  : the `Conversation` the items are selected from
            - session   : the current `Session` of `conv`
            - query : the (formatted) user query, forwarded to the selectors (similarity search)

            - selectors : an ordered mapping `{key : selector}` (defaults to `_default_selectors`),
                          `selector` being a name, a callable or a `dict` (`{'name' : ...}`) which
                          may also carry `max_length` (`float` = ratio of the global budget),
                          `conv_attr` (the attribute to select from), `items`, and `scope`
                          (for the `messages` history : `'session'` (default) or
                          `'conversation'`, see `Conversation.history`)
            - max_length    : the global token budget, consumed key by key
            - measure   : `callable(message) -> int`, the length of a message of the history as it is
                          rendered (its tool items, its images : `BaseLLM.count_message`), given to
                          the `messages` selector only (default : the length of its text)
            - exclude   : ids of messages left out of the history (the message of a turn already added
                          to its session, when its context is selected again)
            - return_length : whether the number of tokens selected is returned as well

            - documents : the documents of the turn, the items of the `paragraphs` key (parsed by its
                          selector), unless already parsed `paragraphs` are given
            - attachments   : the files attached to the query : their names are added to the query
                              the selectors match against (never to the message of the turn)
            - kwargs    : forwarded to the selectors ; any `{key}_selector` entry overrides
                          (or adds, at the end) the selector for `{key}`
        Return :
            - context   : a `dict` `{key : selected items}`, forwarded to the prompt formatter
            - length    : (with `return_length`) the number of tokens of the selected items (the
                          selectors without budget not counted)

        The `messages` items come from `conv.history(scope, session)`, the `paragraphs` ones from
        the given `paragraphs` or `documents`, every other key from the attribute `conv_attr` of the
        `Conversation` (default : the key itself).

        Every selector also receives `selected` : a (shallow) copy of the context selected by the
        previous keys (read-only), e.g. for the `episodic` selector to drop what is already in
        the prompt. Note that `selected['messages']` may hold `dict` items (the messages whose
        multimodal content was filtered, see `filter_multimodal_content`)
    """
    if selectors is None:
        selectors = _default_selectors.copy()
    else:
        # never mutate the caller's mapping (the `{key}_selector` overrides below)
        selectors = collections.OrderedDict(selectors)

    for k in list(kwargs.keys()):
        if k.endswith('_selector'):
            selectors[k[:-9]] = kwargs.pop(k)

    query = _with_attachments(query, attachments)

    context, remaining_length, total_length = {}, max_length, 0
    for key, selector in selectors.items():
        if not selector:
            continue
        elif remaining_length is not None and remaining_length <= MIN_LENGTH_THRESHOLD:
            logger.warning('The remaining token budget is too small ({}), skipping {}'.format(
                remaining_length, key
            ))
            continue

        selector, options = _selector_options(selector, key, max_length = max_length, remaining_length = remaining_length)
        config  = {** kwargs, 'selected' : dict(context)}
        if 'items' in options: config['items'] = options['items']
        if not _add_candidates(
            config, conv, session, options['conv_attr'], options['scope'], documents = documents, measure = measure,
            exclude = exclude
        ):
            logger.warning('The selector `{}` (key `{}`) has neither `items` nor `conv_attr`, skipping it'.format(
                selector, key
            ))
            continue

        if logger.isEnabledFor(logging.DEBUG):
            # `len` would load a lazy conversation-wide history entirely : only the scope is logged
            logger.debug('Using selector `{}` for key `{}` (max tokens : {}, scope : {})'.format(
                selector, key, options['max_length'], options['scope'] if options['conv_attr'] == 'messages' else None
            ))

        with Timer('{}_selector'.format(key)):
            content, length = select_items(
                query,
                conv    = conv,
                session = session,
                selector    = selector,
                max_length  = options['max_length'],
                ** config
            )
            if key == 'messages':
                content = filter_multimodal_content(content, ** kwargs)

            context[key] = content
            # `length` is `None` when the selector ran without any budget (see `select_all`)
            if remaining_length and length: remaining_length -= length
            if length: total_length += length

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('{} {} selected'.format(len(content), key))

    return (context, total_length) if return_length else context

def _with_attachments(query, attachments):
    """ `query` preceded by the names of its `attachments` : what the RAG selectors match against (the message of the
        turn, and thus the prompt, keeps the original query) """
    if not attachments or 'Attachments' in query: return query

    if isinstance(attachments, str): attachments = [attachments]
    attachments = [os.path.basename(f) for f in attachments]
    return 'Attachments:{}\n\n{}'.format(
        ' ' + attachments[0] if len(attachments) == 1 else ''.join('\n- ' + f for f in attachments), query
    )

def _selector_options(selector, key, *, max_length, remaining_length):
    """
        `(selector, options)` : the selector of `key` without the options of the builder, and these
        options — `max_length` (its budget : a `float` is a ratio of the global budget, always within
        the remaining one), `conv_attr` (default : `key`), `scope` and `items` (only when given)
    """
    options = {'max_length' : remaining_length, 'conv_attr' : key, 'scope' : SESSION}
    if not isinstance(selector, dict): return selector, options

    selector = selector.copy()
    if 'max_length' in selector:
        budget = selector.pop('max_length')
        # a ratio of an unbounded budget (`None` / `inf`) is meaningless : the key keeps the whole budget
        if isinstance(budget, float):
            budget = int(budget * max_length) if max_length not in (None, _inf) else remaining_length
        if remaining_length is not None and budget is not None:
            budget = min(budget, remaining_length)
        options['max_length'] = budget

    for name in ('conv_attr', 'scope', 'items'):
        if name in selector: options[name] = selector.pop(name)
    return selector, options

def _add_candidates(config, conv, session, conv_attr, scope, *, documents = None, measure = None, exclude = None):
    """ Sets the candidates of a key (`config['items']`, unless given) and their options ; `False` without any
        source of items """
    if 'items' in config:
        pass
    elif conv_attr == 'paragraphs' and config.get('paragraphs'):
        # already parsed paragraphs given to the turn (e.g. a page of a document) : selected as is
        config['items'] = config['paragraphs']
    elif conv_attr == 'paragraphs':
        config.update({'items' : documents, 'documents' : documents})
    elif conv_attr == 'messages':
        # a fresh `list` (`session`) or a lazy `History` (`conversation`) : never mutated
        config['items'] = conv.history(scope, session)
    elif conv_attr:
        config['items'] = getattr(conv, conv_attr).copy()
    else:
        return False

    if conv_attr == 'messages':
        if measure is not None: config['measure'] = measure
        if exclude and isinstance(config['items'], list):
            config['items'] = [item for item in config['items'] if str(item.get('id', None)) not in exclude]
    return True

def filter_multimodal_content(_messages,
                              /,
                              *,

                              max_image = None,
                              max_audio = None,
                              max_video = None,
                              max_screenshot    = None,

                              keep_last_n_image = None,
                              keep_last_n_audio = None,
                              keep_last_n_video = None,
                              keep_last_n_screenshot    = 1,
                              ** _
                             ):
    """
        Drops the multimodal parts of `_messages` exceeding the `max_{type}` (total) and
        `keep_last_n_{type}` (recency) limits, returning a filtered **copy**.

        Note : `_messages` is the *selected history*, the current query being added to the
        context afterwards (see `BaseLLM.infer`). The running counter `n` is therefore
        incremented on a `user` message **before** its content is inspected, so
        `keep_last_n_{type} = 1` keeps the multimodal parts of the current turn only.
    """
    filters = {
        'max_audio' : max_audio or _inf,
        'max_image' : max_image or _inf,
        'max_video' : max_video or _inf,
        'max_screenshot'    : max_screenshot or _inf,

        'keep_last_n_audio' : keep_last_n_audio or _inf,
        'keep_last_n_image' : keep_last_n_image or _inf,
        'keep_last_n_video' : keep_last_n_video or _inf,
        'keep_last_n_screenshot'    : keep_last_n_screenshot or _inf
    }
    if all(v == _inf for v in filters.values()): return _messages

    count = {'audio' : 0, 'image' : 0, 'video' : 0, 'screenshot' : 0}

    n = 0
    items = _messages.copy()
    for i in reversed(range(len(items))):
        item = items[i]
        if item['role'] == 'user': n += 1
        if isinstance(item['content'], str):
            continue

        _rm_index = []
        for j, c in enumerate(item['content']):
            # only the multimodal parts are filtered (text, reasoning, ... are kept as is)
            if c.get('type', 'text') not in count:
                continue
            elif n >= filters['keep_last_n_{}'.format(c['type'])]:
                _rm_index.append(j)
            elif count[c['type']] >= filters['max_{}'.format(c['type'])]:
                _rm_index.append(j)
            elif c.get('screenshot', False) and (
                n >= filters['keep_last_n_screenshot'] or count['screenshot'] >= filters['max_screenshot']
            ):
                _rm_index.append(j)
            else:
                count[c['type']] += 1
                if c.get('screenshot', False): count['screenshot'] += 1

        if _rm_index:
            item = item.copy() if isinstance(item, dict) else item.to_json()
            item['content'] = item['content'].copy()
            for idx in reversed(_rm_index): item['content'].pop(idx)
            items[i] = item

    return items
