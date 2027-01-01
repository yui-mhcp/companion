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
    `CreatePost` : the atelier of the posts — an `InnerTool` whose inner conversations write a post (`create_post()`)
    with the members of its policy, then publish it on its **targets** (given by its configuration, never by the agent :
    see `targets/`). Every hook receives the `InnerContext` of the inner conversation (`ctx`), the draft lives in its
    state (`ctx.state`) :
        - `text`            : the text of the post ;
        - `alt`             : `{image, text}`, the description of an image (its alternative text on the platforms),
                              bound to the image it describes (a newer image needs its own) ;
        - `without_image`   : the image an approver removed from the post (a newer image is joined again) ;
        - `attempts`        : `{target : key}`, the key of a publication drawn before its first attempt (see
                              `PostTarget.new_key`), given again to a later attempt ;
        - `published`       : `{target : publication}`.

    - **its draft** : written by the agent with `write_post(text)` (its own tool in the inner conversation), which tells
      its length and its problems (see `checks.py`) ; the agent sees it at each turn (`agent_view`) ;
    - **its image** : the last image a person sent in the inner conversation (never a copy of the parent), joined unless
      an approver removed it, described by the agent with `write_image_description(text)` (offered while an image is
      joined) — the text of the post is never written again for a new image ;
    - **its display** : the draft as it will be published (its text, its image and the description of it), its length per
      target, its problems (`display`) ;
    - **its name** : the minute of its opening (`2026-12-22-14h05`, in the time zone of the inner conversation). A post
      is never opened again : each call opens a new inner conversation ;
    - **its review** : per target, its length against its limit (flagged beyond), published by its API or by hand, its
      problems, its image (told when an approver removed it), its text and the description of its image editable, its image joined or removed (an `EditableChoice`) — the same checks (`EditRefused`) ;
    - **its delivery** : target by target, each publication written in the state before the next one (`published`) — a
      delivery after a partial failure skips the targets published already, and gives a target the key of its earlier
      attempt (a publication made although its call failed is found again, never made twice). A failure keeps the inner
      conversation open (`DeliveryRefused`, the reason told to the agent) ;
    - **its output** : the post published, its links on the targets the agent knows of (`PostTarget.visible`) and its
      text, else why it was not published, then the summaries.

    Arguments : its `targets` (`PostTarget`s or `{target : kind, ** kwargs}`, at least one), and those of `InnerTool`
    (`policy`, `place`).
"""

import os
import logging

from utils.translation import Translation, get_translation
from models.nlu.dates import to_datetime
from models.nlu.conversations.inner import ADMIN, DELIVERED, InnerPolicy
from models.nlu.tools import Tool
from models.nlu.tools.inner import (
    TEXT, InnerTool, DeliveryRefused, EditableChoice, EditableText, EditRefused, Notice, Fact, Facts, Media, Note, Text,
    View, with_reason
)
from .checks import check_post
from .counting import count_graphemes
from .media import ImageError, last_image, prepare_image
from .targets import Post, TargetError, target_from_spec

logger = logging.getLogger(__name__)

# the family of the cards of its inner conversations
POST_FAMILY = 'post'
# their single entry in the index of the memory
POST_INDEX  = 'posts'
# the name of an inner conversation : the minute of its opening
NAME_FORMAT = '%Y-%m-%d-%Hh%M'
# the values of the editable choice of the image
JOINED      = 'joined'
REMOVED     = 'removed'

_TEXTS  = {
    # what the agent sees of the inner conversation (`agent_view`), and hears (`notices`)
    'no_draft'      : Translation(
        fr = 'Aucun brouillon pour l\'instant. Écris-le avec `write_post(text)`.',
        en = 'No draft yet. Write it with `write_post(text)`.'
    ),
    'draft'         : Translation(fr = 'Le brouillon du post :', en = 'The draft of the post:'),
    'no_image'      : Translation(
        fr = 'Il n\'y a pas d\'image attachée au post.', en = 'There is no image attached to the post.'
    ),
    'to_describe'   : Translation(
        fr = 'L\'image n\'a pas encore de description, écris-la avant de finaliser.',
        en = 'The image has no description yet, write it before finishing.'
    ),
    'described'     : Translation(
        fr = 'La description de l\'image du post :\n{alt}', en = 'The description of the image of the post:\n{alt}'
    ),
    'image_sent'    : Translation(
        fr = 'Une image est envoyée dans le fil : elle sera jointe au post. Décris ce qu\'elle montre avec '
             '`write_image_description(text)`.',
        en = 'An image is sent in the thread: it will be joined to the post. Describe what it shows with '
             '`write_image_description(text)`.'
    ),
    'to_fix'        : Translation(fr = 'À corriger : {problems}', en = 'To fix: {problems}'),
    # why the agent may not propose the delivery yet (`ready`)
    'not_ready'     : Translation(
        fr = 'Le brouillon n\'est pas prêt à être publié. {problems}',
        en = 'The draft is not ready to be published. {problems}'
    ),
    # the review (what its approver reads)
    'title'         : Translation(fr = 'Nouveau post', en = 'New post'),
    # what the clients show of it while it is written (`display`)
    'draft_title'   : Translation(fr = 'Brouillon du post', en = 'Draft of the post'),
    'not_written'   : Translation(fr = 'Pas encore de brouillon.', en = 'No draft yet.'),
    'by_api'        : Translation(fr = 'publié par son API', en = 'published by its API'),
    'by_hand'       : Translation(fr = 'à publier à la main', en = 'to publish by hand'),
    'published_on'  : Translation(fr = 'déjà publié', en = 'published already'),
    'text_label'    : Translation(fr = 'Texte', en = 'Text'),
    'alt_label'     : Translation(fr = 'Description de l\'image', en = 'Description of the image'),
    'image_label'   : Translation(fr = 'Image', en = 'Image'),
    'joined'        : Translation(fr = 'Jointe au post', en = 'Joined to the post'),
    'removed_label' : Translation(fr = 'Retirée', en = 'Removed'),
    'removed_image' : Translation(fr = 'Image retirée du post', en = 'Image removed from the post'),
    # the delivery
    'image_missing' : Translation(
        fr = 'L\'image du brouillon n\'est plus disponible : envoie-la à nouveau.',
        en = 'The image of the draft is not available anymore: send it again.'
    ),
    'image_failed'  : Translation(
        fr = 'L\'image ne peut pas être préparée : {error}', en = 'The image cannot be prepared: {error}'
    ),
    'failed'        : Translation(
        fr = 'La publication sur {target} a échoué : {reason}', en = 'The publication on {target} failed: {reason}'
    ),
    'partly'        : Translation(fr = 'Déjà publié sur : {targets}.', en = 'Published already on: {targets}.'),
    # the output given back to the parent
    'published'     : Translation(fr = 'Ton post est publié.', en = 'Your post is published.'),
    'published_url' : Translation(fr = 'Ton post est publié sur {target} : {url}', en = 'Your post is published on {target}: {url}'),
    'post_text'     : Translation(fr = 'Son texte : « {text} »', en = 'Its text: "{text}"'),
    'not_published' : {
        'refused'       : Translation(
            fr = 'L\'écriture du post a été refusée{reason}.', en = 'The writing of the post was refused{reason}.'
        ),
        'abandoned'     : Translation(
            fr = 'L\'écriture du post a été abandonnée{reason}.', en = 'The writing of the post was abandoned{reason}.'
        ),
        'interrupted'   : Translation(
            fr = 'L\'écriture du post a été interrompue{reason}.', en = 'The writing of the post was interrupted{reason}.'
        )
    },
    'still_published'   : Translation(
        fr = 'Il a tout de même été publié sur {target} : {url}', en = 'It was published on {target} nonetheless: {url}'
    )
}

class _DraftTool(Tool):
    """ A tool of the agent in an inner conversation of `CreatePost` : `owner` (the atelier), `ctx` (the context of the
        turn) """
    def __init__(self, function = None, *, owner = None, ctx = None, ** kwargs):
        super().__init__(function, ** kwargs)
        self.owner  = owner
        self.ctx    = ctx

class WritePost(_DraftTool):
    """ Writes (or replaces) the text of the draft, in the state of the inner conversation, and tells its length (its
        characters as a reader counts them, with the limit when it is too long), whether it is the same text as before,
        its image and its problems (the draft is written all the same : its problems are fixed before its delivery is
        proposed). The description of the image is kept """
    name    = 'write_post'
    description = Translation(
        fr = 'Écrit le texte du post, ou le remplace.', en = 'Writes the text of the post, or replaces it.'
    )
    parameters  = {
        'text'  : Translation(fr = 'Le texte du post, tel qu\'il sera publié.', en = 'The text of the post, as it will be published.')
    }
    messages    = {
        'empty'     : Translation(fr = 'Le texte du post est vide.', en = 'The text of the post is empty.'),
        'written'   : Translation(fr = 'Le brouillon est écrit.', en = 'The draft is written.'),
        'replaced'  : Translation(fr = 'Le brouillon est remplacé.', en = 'The draft is replaced.'),
        'unchanged' : Translation(
            fr = 'Ce texte est identique au brouillon précédent, rien n\'a changé.',
            en = 'This text is identical to the previous draft, nothing changed.'
        ),
        'cut'       : Translation(
            fr = 'Pour le raccourcir, supprime une phrase entière.', en = 'To shorten it, remove a whole sentence.'
        ),
        'length'    : Translation(
            fr = 'La longueur du post est de {count} caractères.', en = 'The post is {count} characters long.'
        ),
        'too_long'  : Translation(
            fr = 'La longueur du post est de {count} caractères. {advice}',
            en = 'The post is {count} characters long. {advice}'
        )
    }

    def call(self, text : str):
        text = (text or '').strip()
        if not text: raise self.error('empty')
        previous  = self.ctx.state.get('text', None)
        unchanged = text == previous
        if not unchanged: self.ctx.state.update(text = text)
        self.log('unchanged' if unchanged else 'replaced' if previous else 'written')
        # its length as a reader counts it : the length line tells a text too long, its limit and how much to remove
        too_long = next((p for p in self.owner._problems(self.ctx, for_agent = True) if p.code == 'too_long'), None)
        if too_long is not None: self.log('too_long', count = count_graphemes(text), advice = too_long.text)
        else: self.log('length', count = count_graphemes(text))
        if unchanged and too_long is not None: self.log('cut')
        self.log(self.owner.status_text(self.ctx, told = ('too_long', )))
        return None

class WriteImageDescription(_DraftTool):
    """ Writes (or replaces) the description of the image joined to the post, bound to this image, and tells the
        problems of the draft """
    name    = 'write_image_description'
    description = Translation(
        fr = 'Écrit la description de l\'image jointe au post, ou la remplace.',
        en = 'Writes the description of the image joined to the post, or replaces it.'
    )
    parameters  = {
        'text'  : Translation(
            fr = 'Une description courte de ce que montre l\'image.', en = 'A short description of what the image shows.'
        )
    }
    messages    = {
        'empty'     : Translation(fr = 'La description est vide.', en = 'The description is empty.'),
        'no_image'  : Translation(
            fr = 'Aucune image n\'est jointe au post.', en = 'No image is joined to the post.'
        ),
        'written'   : Translation(fr = 'La description de l\'image est écrite.', en = 'The description of the image is written.')
    }

    def call(self, text : str):
        text = (text or '').strip()
        if not text: raise self.error('empty')
        image = self.owner.joined_image(self.ctx)
        if image is None: raise self.error('no_image')
        self.ctx.state.update(alt = {'image' : image, 'text' : text})
        self.log('written')
        if self.ctx.state.get('text', None): self.log(self.owner.status_text(self.ctx))
        return None

class CreatePost(InnerTool):
    """ The atelier of the posts (see the module docstring) """
    name    = 'create_post'
    description = Translation(
        fr = 'Ouvre un fil pour écrire un post à publier sur tes réseaux, à partir de ce qui vient d\'être dit. Le post '
             'est relu avant d\'être publié.',
        en = 'Opens a thread to write a post to publish on your networks, from what was just said. The post is reviewed '
             'before it is published.'
    )
    parameters  = {}
    place   = Translation(
        fr = 'Ici, tu écris un post à publier. Tu écris son texte avec `write_post(text)`, et tu l\'ajustes avec les '
             'remarques qu\'on te fait. Quand une image est envoyée dans le fil, elle est jointe au post : décris ce '
             'qu\'elle montre avec `write_image_description(text)`. Quand le post te convient, propose de le publier '
             'avec `finish()`. Tu peux aussi abandonner avec `abandon(reason)`.',
        en = 'Here, you write a post to publish. You write its text with `write_post(text)`, and you adjust it with the '
             'remarks you are given. When an image is sent in the thread, it is joined to the post: describe what it '
             'shows with `write_image_description(text)`. When the post suits you, propose to publish it with '
             '`finish()`. You may also abandon with `abandon(reason)`.'
    )
    policy  = InnerPolicy(
        approve_open = (ADMIN, ), approve_close = (ADMIN, ), family = {
            'name' : POST_FAMILY, 'kind' : POST_FAMILY, 'index' : POST_INDEX
        }
    )

    def __init__(self, function = None, *, targets = None, ** kwargs):
        super().__init__(function, ** kwargs)
        self.targets    = [target_from_spec(spec) for spec in targets or ()]
        if not self.targets: raise ValueError('`create_post` needs at least one target')
        names = [target.name for target in self.targets]
        if len(set(names)) != len(names): raise ValueError('The targets of `create_post` have distinct names : {}'.format(names))

    def call(self):
        return self.open_inner()

    ##############################
    #           Hooks            #
    ##############################

    def inner_name(self, ctx):
        """ The minute of its opening (`NAME_FORMAT`), in the time zone of the inner conversation (`None` : unknown) """
        now = ctx.now
        if now is None:
            now = next((event.get('time', None) for event in getattr(ctx.inner, 'events', None) or ()), None)
        if now is None: return None
        return to_datetime(now, ctx.timezone).strftime(NAME_FORMAT)

    def tools(self, ctx):
        """ `write_post`, and `write_image_description` while an image is joined to the post """
        tools = [WritePost(owner = self, ctx = ctx)]
        if self.joined_image(ctx) is not None: tools.append(WriteImageDescription(owner = self, ctx = ctx))
        return tools

    def agent_view(self, ctx):
        """ The draft as it is now, its image, and what to fix """
        if not ctx.state.get('text', None):
            return '\n'.join([_text('no_draft', ctx.lang), self._image_line(ctx)])
        return '\n'.join([_text('draft', ctx.lang), ctx.state['text'], ''] + self._status_lines(ctx))

    def notices(self, ctx):
        """ An image joined to the post : its description to write (keyed by the image : said again for a new one),
            unless it is described already (e.g. in the turn it was sent in) """
        image = self.joined_image(ctx)
        if image is None or self.image_description(ctx, image): return []
        return [Notice('image:' + image, '[{}]'.format(_text('image_sent', ctx.lang)))]

    def ready(self, ctx):
        """ A draft without problem : its text, and the description of the image joined to it """
        if not ctx.state.get('text', None): return _text('no_draft', ctx.lang)
        problems = self._problems(ctx, for_agent = True)
        if problems: return _text('not_ready', ctx.lang, problems = ' '.join(problem.text for problem in problems))
        return None

    def display(self, ctx):
        """ The draft as it is now : its text, its image with its description, per target its length, its problems — before
            the draft : its image only """
        text, image = ctx.state.get('text', None), self.joined_image(ctx)
        blocks = [Text(text) if text else Note(_text('not_written', ctx.lang))]
        if image is not None:
            alt = self.image_description(ctx, image)
            blocks.append(Media(image, alt = alt, label = _text('alt_label', ctx.lang)))
        if text: blocks.extend(self._checks(ctx))
        return View(_text('draft_title', ctx.lang), blocks, summary = text or _text('not_written', ctx.lang))

    def preview(self, ctx):
        """ Per target : its length against its limit (flagged beyond), how it is published, whether it is published
            already. Then its problems and its image, shown too once an approver removed it (it may be joined again).
            `None` : no draft """
        if not ctx.state.get('text', None): return None
        blocks, image = self._checks(ctx), last_image(ctx.inner, ctx.turn)
        if image:
            label = _text('alt_label' if self.joined_image(ctx) else 'removed_image', ctx.lang)
            blocks.append(Media(image, alt = self.image_description(ctx, image), label = label))
        return View(_text('title', ctx.lang), blocks)

    def editable(self, ctx):
        """ The text of the post and, with an image sent in the inner conversation, its description and whether it is
            joined (none before the draft) """
        if not ctx.state.get('text', None): return []
        lang  = ctx.lang
        texts = [EditableText('text', ctx.state['text'], label = _text('text_label', lang), format = TEXT)]
        image = last_image(ctx.inner, ctx.turn)
        if image:
            texts.append(EditableText(
                'alt', self.image_description(ctx, image) or '', label = _text('alt_label', lang), format = TEXT
            ))
            texts.append(EditableChoice(
                'image', JOINED if self.joined_image(ctx) else REMOVED, label = _text('image_label', lang),
                choices = [(JOINED, _text('joined', lang)), (REMOVED, _text('removed_label', lang))]
            ))
        return texts

    def edit(self, ctx, edits):
        """ The text, the description of the image and whether it is joined, edited by an approver : the post they make
            checked as the draft of the agent (`EditRefused`), then written in the state """
        image   = last_image(ctx.inner, ctx.turn)
        text    = (edits.get('text', ctx.state.get('text', None)) or '').strip() or None
        alt     = (edits.get('alt', self.image_description(ctx, image)) or '').strip() or None
        removed = edits.get('image', JOINED if self.joined_image(ctx) else REMOVED) == REMOVED
        problems = check_post(text, self.targets, alt = alt, image = bool(image) and not removed, lang = ctx.lang)
        if problems: raise EditRefused(' '.join(problem.text for problem in problems))
        values = {'text' : text}
        if image:
            values['without_image'] = image if removed else None
            if 'alt' in edits: values['alt'] = {'image' : image, 'text' : alt} if alt else None
        ctx.state.update(values)

    def deliver(self, ctx):
        """
            The post published on each target not published yet (`published` : each publication written in the state
            before the next target), its image prepared once, each target given the key of its earlier attempt
            (`attempts`). Returns `{text, alt, image, publications}` — raises `DeliveryRefused` (a problem of the draft,
            its image, a target failing : its reason, with the targets published already)
        """
        lang = ctx.lang
        problems = self._problems(ctx)
        if problems: raise DeliveryRefused(' '.join(problem.text for problem in problems))

        text, path = ctx.state['text'], self.joined_image(ctx)
        alt        = self.image_description(ctx, path) or ''
        published  = dict(ctx.state.get('published', None) or {})
        pending    = [target for target in self.targets if target.name not in published]
        images     = []
        if path and pending:
            if not os.path.isfile(path): raise DeliveryRefused(_text('image_missing', lang))
            bounds = [target.max_image_bytes for target in pending if target.max_image_bytes]
            try:
                images = [prepare_image(path, alt = alt, max_bytes = min(bounds) if bounds else None)]
            except ImageError as e:
                raise DeliveryRefused(_text('image_failed', lang, error = e))

        post = Post(text, images)
        for target in pending:
            attempts = dict(ctx.state.get('attempts', None) or {})
            key, retry = attempts.get(target.name, None), target.name in attempts
            if not retry:
                key = target.new_key()
                if key is not None: ctx.state.update(attempts = {** attempts, target.name : key})
            try:
                publication = target.publish(post, key = key, retry = retry)
            except Exception as e:
                reason = e.reason if isinstance(e, TargetError) else '{} : {}'.format(type(e).__name__, e)
                logger.error('[create_post] The publication of {} on {} failed : {}'.format(ctx.inner.id, target.name, reason))
                message = _text('failed', lang, target = target.name, reason = reason)
                if published: message += ' ' + _text('partly', lang, targets = ', '.join(published))
                raise DeliveryRefused(message)
            published[target.name] = publication
            ctx.state.update(published = dict(published))
            logger.info('[create_post] {} is published on {} : {}'.format(ctx.inner.id, target.name, publication.get('url', None)))

        return {
            'text' : text, 'alt' : alt or None, 'image' : bool(path),
            'publications' : [published[target.name] for target in self.targets if target.name in published]
        }

    def outcome(self, ctx):
        """ `{publications}` : the targets published before the inner conversation closed without delivery (`None` :
            none) """
        published = ctx.state.get('published', None) or {}
        return {'publications' : list(published.values())} if published else None

    def output(self, ctx, closing):
        """ The post published, its links on the targets the agent knows of and its text, else why it was not (and where
            it was published nonetheless), then the summaries """
        lang, status = ctx.lang, closing.status
        result = closing.result if isinstance(closing.result, dict) else {}
        links  = self._visible_links(result.get('publications', None))
        if status == DELIVERED:
            lines = [
                _text('published_url', lang, target = name, url = url) for name, url in links
            ] or [_text('published', lang)]
            text = result.get('text', None) or ctx.state.get('text', None)
            if text: lines.append(_text('post_text', lang, text = text))
        elif status in _TEXTS['not_published']:
            lines = [with_reason(_TEXTS['not_published'][status], closing.reason, lang)]
            lines.extend(_text('still_published', lang, target = name, url = url) for name, url in links)
        else:
            return super().output(ctx, closing)
        lines.extend(self.summary_lines(closing.summaries, lang))
        return '\n'.join(lines)

    ##############################
    #           Helpers          #
    ##############################

    def joined_image(self, ctx):
        """ The image joined to the post : the last one sent in the inner conversation, unless an approver removed it
            (`None` : none) """
        image = last_image(ctx.inner, ctx.turn)
        return image if image is not None and image != ctx.state.get('without_image', None) else None

    def image_description(self, ctx, image):
        """ The description written for `image` (`None` : none, or written for another image) """
        alt = ctx.state.get('alt', None)
        if not image or not isinstance(alt, dict) or alt.get('image', None) != image: return None
        return alt.get('text', None) or None

    def status_text(self, ctx, told = ()):
        """ The image of the draft, then what to fix (but the problems whose codes are `told` already) — never that
            it is ready (the agent would propose the delivery at once) """
        return '\n'.join(self._status_lines(ctx, told = told))

    def _status_lines(self, ctx, told = ()):
        lang  = ctx.lang
        lines = [self._image_line(ctx)]
        problems = self._problems(ctx, for_agent = True)
        # a missing description is told by the line of the image
        to_fix   = [problem for problem in problems if problem.code != 'alt_missing' and problem.code not in told]
        if to_fix: lines.append(_text('to_fix', lang, problems = ' '.join(problem.text for problem in to_fix)))
        return lines

    def _image_line(self, ctx):
        """ What the agent reads of the image of the post : none (none sent, or removed by an approver), without
            description, or its description """
        image = self.joined_image(ctx)
        if image is None: return _text('no_image', ctx.lang)
        alt = self.image_description(ctx, image)
        return _text('described', ctx.lang, alt = alt) if alt else _text('to_describe', ctx.lang)

    def _checks(self, ctx):
        """ The blocks telling how the draft stands : its length per target, then its problems """
        return [Facts(self._facts(ctx))] + [Note(problem.text, warn = True) for problem in self._problems(ctx)]

    def _facts(self, ctx):
        """ Per target : the length of the draft against its limit (flagged beyond), how it is published, whether it is
            published already """
        text, lang, facts = ctx.state['text'], ctx.lang, []
        published = ctx.state.get('published', None) or {}
        for target in self.targets:
            count  = target.count(text)
            values = ['{} / {}'.format(count, target.max_length), _text('by_hand' if target.manual else 'by_api', lang)]
            if target.name in published:
                values.append('{} {}'.format(_text('published_on', lang), published[target.name].get('url', None) or '').strip())
            facts.append(Fact(label = target.name, values = values, warn = count > target.max_length))
        return facts

    def _problems(self, ctx, *, for_agent = False):
        """ The problems of the draft of `ctx` (see `checks.check_post`) """
        image = self.joined_image(ctx)
        return check_post(
            ctx.state.get('text', None), self.targets, alt = self.image_description(ctx, image), image = image is not None,
            lang = ctx.lang, for_agent = for_agent
        )

    def _visible_links(self, publications):
        """ `[(target, url)]` of the `publications` on a target the agent knows of, with a link """
        visible = {target.name for target in self.targets if target.visible}
        return [
            (publication['target'], publication['url']) for publication in publications or ()
            if isinstance(publication, dict) and publication.get('target', None) in visible and publication.get('url', None)
        ]

def _text(key, lang, ** kwargs):
    return get_translation(_TEXTS[key], lang).format(** kwargs)
