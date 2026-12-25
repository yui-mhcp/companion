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
    `CreateSkill` : the atelier of the skills — an `InnerTool` whose inner conversations write a skill
    (`create_skill(name = None)`) with the members and agents of its policy (e.g. a coding agent), in the folder of the
    workshop (`SkillLibrary.workshop_path`, its `workspace`). In the inner conversation, the agent tries the skill of
    that folder (the offer of the skills of a turn holds it there only). Every hook receives the `InnerContext` of the
    inner conversation (`ctx`).

        - **its name** : the argument `name` when it names an active skill (a skill to improve), else the `name` of the
          `SKILL.md` written in its folder — never an active skill the inner conversation was not opened on. Another
          `name` is a suggestion its agents read, and the name of an inner conversation closed before any skill was
          written (its cards, and the same suggestion opening it again) ;
        - **opened again** by its name or its id. An active skill without workshop in this conversation is copied into the
          folder of a new inner conversation (`on_open`) ;
        - **its review** : the difference with the active skill, its dependencies, its network and its secrets (flagged),
          and its `SKILL.md`, editable (a manifest of the same name, written in place : `edit`). A new skill written
          under the name of an active skill is flagged (`taken`), and refused at its delivery ;
        - **its delivery** : the skill installed by the library (`SkillLibrary.install` : its tests and those of the active
          skills, then copied in place), then the folder of the inner conversation removed. A refusal keeps the inner
          conversation open (`DeliveryRefused`, the reason told to the agent). An inner conversation closed without
          delivery keeps its folder ;
        - **what its agent hears** (`notices`) : as soon as a skill of its folder can be called, that it is ready to be
          tried and how to call it (with how its dates are written) — again when its call changes ;
        - **its delivery is proposed** (`finish`) only once every skill of its folder that can be called was tried
          (called since the opening : `ready`, from `ctx.calls`) — proposed without a word, the agent is asked how its
          trial went (`finish_prompt`) ;
        - **its output** : how long the session took and the last summaries of the inner conversation, then the skill
          created or updated and how to call it (the end of the output, with how its dates are written), else why its
          creation stopped then the summaries — never its version nor its id.

    **Its skills** : the `SkillLibrary` of the request, a resource given by the model (`requires = ('skills', )`) —
    without it, the inner conversation has no folder and nothing to deliver. **Its agents** are given the root of the
    library (`SkillLibrary.root`) and the folder of the python of the skills, first on their `PATH` (`agent_resources`).

    Arguments : the seconds of the tests of a delivery (`test_timeout`, `None` : the default of the runner), and those
    of `InnerTool` (`policy`, `place`).
"""

import os
import shutil
import logging

from utils.translation import Translation, get_translation
from models.nlu.conversations.inner import AGENTS, InnerPolicy
from models.nlu.tools.inner import (
    MARKDOWN, InnerTool, DeliveryRefused, Diff, EditableText, EditRefused, Fact, Facts, Note, Notice, View, succeeded,
    with_reason
)
from models.nlu.tools.skills import (
    MANIFEST, SKILL_FAMILY, SkillError, call_text, check_name, date_kinds, parse_manifest, read_manifest, types_note
)
from models.nlu.tools.skills.files import copy_skill, folder_diff, manifest_names, read_text

logger = logging.getLogger(__name__)

# the bounds of the preview and of a refused delivery : the characters of the difference, of the output of failed tests
MAX_DIFF    = 20000
MAX_TEST_OUTPUT = 1500

_TEXTS  = {
    'created'       : Translation(
        fr = 'Ta nouvelle compétence `{skill}` est créée : {description}',
        en = 'Your new skill `{skill}` is created: {description}'
    ),
    'updated'       : Translation(
        fr = 'Ta compétence `{skill}` est mise à jour : {description}',
        en = 'Your skill `{skill}` is updated: {description}'
    ),
    'use'           : Translation(
        fr = 'Quand tu en auras besoin, tu pourras l\'appeler directement : `{call}`.',
        en = 'Whenever you need it, you will be able to call it directly: `{call}`.'
    ),
    'not_created'   : {
        'refused'       : Translation(
            fr = 'La création de {skill} a été refusée{reason}.', en = 'The creation of {skill} was refused{reason}.'
        ),
        'abandoned'     : Translation(
            fr = 'La création de {skill} a été abandonnée{reason}.', en = 'The creation of {skill} was abandoned{reason}.'
        ),
        'interrupted'   : Translation(
            fr = 'La création de {skill} a été interrompue{reason}.', en = 'The creation of {skill} was interrupted{reason}.'
        )
    },
    'unnamed_skill' : Translation(fr = 'ta nouvelle compétence', en = 'your new skill'),
    'no_skill'      : Translation(
        fr = 'Aucune compétence `{skill}` dans le dossier de travail (un dossier `{skill}/` avec son `SKILL.md`).',
        en = 'No skill `{skill}` in the working folder (a folder `{skill}/` with its `SKILL.md`).'
    ),
    'unnamed'       : Translation(
        fr = 'Aucune compétence n\'est encore écrite : aucun `SKILL.md` valide dans le dossier de travail.',
        en = 'No skill is written yet: no valid `SKILL.md` in the working folder.'
    ),
    'manifest'      : Translation(fr = 'Le `SKILL.md` est invalide : {error}', en = 'The `SKILL.md` is invalid: {error}'),
    'renamed'       : Translation(
        fr = 'Le skill s\'appelle `{found}`, mais cette compétence s\'appelle `{skill}` : son nom ne change plus.',
        en = 'The skill is named `{found}`, but this skill is named `{skill}`: its name does not change anymore.'
    ),
    'taken'         : Translation(
        fr = 'Le nom `{skill}` est celui d\'une compétence active : choisis-en un autre.',
        en = 'The name `{skill}` is the one of an active skill: choose another one.'
    ),
    'tests'         : Translation(
        fr = 'Les tests de `{skill}` échouent :\n{output}', en = 'The tests of `{skill}` fail:\n{output}'
    ),
    'broken'        : Translation(
        fr = 'Les tests de la compétence active `{skill}` échouent avec celle-ci (une dépendance ?) :\n{output}',
        en = 'The tests of the active skill `{skill}` fail with this one (a dependency?):\n{output}'
    ),
    # the preview of a workshop (what its approver reads)
    'new_skill'     : Translation(fr = 'Nouvelle compétence `{skill}`', en = 'New skill `{skill}`'),
    'new_version'   : Translation(fr = 'Nouvelle version de `{skill}`', en = 'New version of `{skill}`'),
    'dependencies'  : Translation(fr = 'Dépendances', en = 'Dependencies'),
    'network'       : Translation(fr = 'Réseau', en = 'Network'),
    'secrets'       : Translation(fr = 'Secrets', en = 'Secrets'),
    # what the agent hears when a skill of the folder can be called, and why it may not propose the delivery yet
    'ready'         : Translation(
        fr = 'La compétence `{skill}` est prête à être essayée. Appelle-la directement : `{call}`.',
        en = 'The skill `{skill}` is ready to be tried. Call it directly: `{call}`.'
    ),
    'not_tried'     : Translation(
        fr = 'Tu n\'as pas encore essayé `{skill}` : appelle-la d\'abord (`{call}`), puis dis ce que tu en penses.',
        en = 'You have not tried `{skill}` yet: call it first (`{call}`), then say what you think of it.'
    ),
    # the result of a `finish` called without a word : the agent tells how its trial went
    'proposed'      : Translation(
        fr = 'Ta proposition a été envoyée, explique comment s\'est passé ton essai.',
        en = 'Your proposal was sent, explain how your trial went.'
    ),
    'edit_renamed'  : Translation(
        fr = 'Le nom `{found}` du `SKILL.md` doit rester `{skill}`.',
        en = 'The name `{found}` of the `SKILL.md` must stay `{skill}`.'
    )
}

class CreateSkill(InnerTool):
    """ The atelier of the skills (see the module docstring) """
    name    = 'create_skill'
    key     = 'name'
    description = Translation(
        fr = 'Crée une compétence (un outil que tu pourras appeler ensuite) avec l\'aide d\'un agent de code, à partir de '
             'ce qui vient d\'être dit. Avec le nom d\'une de tes compétences, ou d\'une création laissée en cours, tu la '
             'reprends.',
        en = 'Creates a skill (a tool you can call afterwards) with the help of a coding agent, from what was just said. '
             'With the name of one of your skills, or of a creation left unfinished, you take it up again.'
    )
    parameters  = {
        'name'  : Translation(
            fr = 'Le nom d\'une compétence à reprendre. Pour une nouvelle, un nom que tu suggères (minuscules, chiffres '
                 'et `_`) : le nom définitif est choisi pendant sa création.',
            en = 'The name of a skill to take up again. For a new one, a name you suggest (lowercase letters, digits and '
                 '`_`): the final name is chosen while it is created.'
        )
    }
    messages    = {
        ** InnerTool.messages,
        'invalid_name'  : Translation(
            fr = 'Le nom d\'une compétence est en minuscules, chiffres et `_`, et commence par une lettre : {error}',
            en = 'The name of a skill is made of lowercase letters, digits and `_`, starting with a letter: {error}'
        )
    }
    place   = Translation(
        fr = 'Ici, tu crées une compétence avec un agent de code. Tu dis ce dont tu as besoin et ce que tu penses de son '
             'comportement. Quand on te le demande, tu essaies la compétence en l\'appelant. Quand elle te convient, tu le '
             'dis, puis tu proposes de la livrer avec `finish()` : ton tour s\'arrête sur cet appel. Tu peux aussi '
             'abandonner avec `abandon(reason)`.',
        en = 'Here, you create a skill with a coding agent. You say what you need and what you think of its behaviour. '
             'When you are asked to, you try the skill by calling it. When it suits you, you say so, then you propose to '
             'deliver it with `finish()`: your turn ends on this call. You may also abandon with `abandon(reason)`.'
    )
    policy  = InnerPolicy(
        agents = ('agent:coder', ), speak = ('admin', AGENTS), approve_open = ('admin', ), approve_close = ('admin', ),
        agent_context = 'copies', family = {'name' : SKILL_FAMILY, 'kind' : SKILL_FAMILY}
    )
    # the `SkillLibrary` of the request, a resource given by the model
    requires    = ('skills', )
    skills      = None

    def __init__(self, function = None, *, test_timeout = None, ** kwargs):
        super().__init__(function, ** kwargs)
        self.test_timeout   = test_timeout

    def call(self, name : str = None):
        if name is not None:
            name = name.strip()
            try:
                check_name(name)
            except SkillError as e:
                # the id of a workshop opens it again (`find_inner`)
                if not name.startswith(self.name + '-'): raise self.error('invalid_name', error = e.message)
        return self.open_inner(name = name or None)

    ##############################
    #           Hooks            #
    ##############################


    def on_open(self, ctx):
        """ Its folder made, an active skill it is opened on copied into it (when the folder has none) """
        workspace = self.workspace(ctx)
        if workspace is None: return
        os.makedirs(workspace, exist_ok = True)
        name = ctx.inner.name
        if not name or name not in self._active(): return
        target = os.path.join(workspace, name)
        if os.path.exists(target): return
        copy_skill(os.path.join(self.skills.directory, name), target)
        logger.info('[skills] The skill {} is copied into the workshop {}'.format(name, ctx.inner.id))

    def inner_name(self, ctx):
        """ Its argument `name` when it is an active skill, else the name of the skill of its folder (never an active
            skill it was not opened on) : an unknown `name` is a suggestion, the name of an inner conversation closed
            before any skill was written (its cards, and the same suggestion opening it again) """
        name   = super().inner_name(ctx)
        active = self._active()
        if name and name in active: return name
        skill = self._written_skill(ctx)
        if skill is not None: return skill if skill not in active else None
        return name if ctx.inner.is_closed else None

    def workspace(self, ctx):
        """ The folder of `beta` of the inner conversation : `{beta}/{the id of the inner conversation}` """
        return self.skills.workshop_path(ctx.inner.id) if self.skills is not None else None

    def agent_resources(self, ctx):
        """ `{repository, path}` : the root of the library, the `bin` of the python of the skills (first on the `PATH` of
            the agents) """
        if self.skills is None: return None
        python = self.skills.python
        return {'repository' : self.skills.root, 'path' : [os.path.dirname(python)] if python else []}

    def notices(self, ctx):
        """ Each skill of its folder that can be called : ready to be tried, and how to call it (keyed by its call : said
            again when its call changes) """
        notices = []
        for entry in self._workshop_skills(ctx):
            call  = call_text(entry)
            parts = [_text('ready', ctx.lang, skill = entry.name, call = call)]
            note  = types_note(date_kinds(entry), ctx.lang, soft = self.skills.soft_dates)
            if note: parts.append(note)
            notices.append(Notice('skill:' + call, '[{}]'.format(' '.join(parts))))
        return notices

    def ready(self, ctx):
        """ A skill of its folder that can be called and was never called since the opening : tried first """
        called = ctx.calls
        for entry in self._workshop_skills(ctx):
            if entry.name not in called: return _text('not_tried', ctx.lang, skill = entry.name, call = call_text(entry))
        return None

    def finish_prompt(self, ctx):
        """ A delivery proposed without a word : the agent tells how its trial went """
        return _text('proposed', ctx.lang)

    def preview(self, ctx):
        """ The skill of the inner conversation against the active one — its dependencies, its network and its secrets
            (both flagged), its problem and the difference of its folder (`None` : no skill written yet) """
        name, folder = self._reviewed(ctx)
        if folder is None: return None
        lang    = ctx.lang
        active  = self._active()
        taken   = self._taken_skill(ctx)
        new     = taken is not None or name not in active
        facts, error = [], None
        try:
            manifest = read_manifest(folder)
            for key, values, warn in (
                ('dependencies', manifest.dependencies, False), ('network', manifest.network, True),
                ('secrets', manifest.secrets, True)
            ):
                if values: facts.append(Fact(label = _text(key, lang), values = list(values), warn = warn))
        except SkillError as e:
            error = str(e)
        if taken is not None: error = _text('taken', lang, skill = taken)
        previous = os.path.join(self.skills.directory, name) if name in active else None
        blocks = [Facts(facts)] if facts else []
        if error is not None: blocks.append(Note(error, warn = True))
        blocks.append(Diff(folder_diff(previous, folder, max_chars = MAX_DIFF)))
        return View(_text('new_skill' if new else 'new_version', lang, skill = name), blocks)

    def reviewable(self, ctx):
        """ Whether a skill is written in the folder of the inner conversation """
        return self._reviewed(ctx)[1] is not None

    def editable(self, ctx):
        """ The `SKILL.md` of the skill of the inner conversation (none before it is written) """
        name, folder = self._reviewed(ctx)
        if folder is None: return []
        return [EditableText(MANIFEST, read_text(os.path.join(folder, MANIFEST)), format = MARKDOWN)]

    def outcome(self, ctx):
        """ `{skill, delivered : False}` : its name (`None` : none), its code kept in its folder """
        return {'skill' : ctx.inner.name or self._written_skill(ctx), 'delivered' : False}

    def output(self, ctx, closing):
        """ How long the session took (`closing.duration`, a delivery only) and the summaries, then the skill created
            (or updated) and how to call it — the end of the output, with how its dates are written (`dates` of the
            result) —, else why its creation stopped (`closing.reason`) then the summaries. Its version is never shown
            (the result keeps it) """
        lang, status = ctx.lang, closing.status
        result = closing.result if isinstance(closing.result, dict) else {}
        skill  = result.get('skill', None) or ctx.inner.name
        if status == 'delivered' and skill and result.get('version', None):
            description = (result.get('description_fr', None) if lang == 'fr' else None) or result.get('description', '')
            description = _uncapitalized(description.strip()) if description else ''
            line = _text('created' if result.get('new', True) else 'updated', lang, skill = skill, description = description)
            if not description: line = line.rstrip(' :') + '.'
            if result.get('call', None): line += ' ' + _text('use', lang, call = result['call'])
            # how the session went first, the skill and its call last : the output ends on what was made
            lines, summary = [], self.summary_lines(closing.summaries, lang)
            if closing.duration is not None:
                lines.append(succeeded(closing.duration, lang) + (' ' + summary.pop(0) if summary else ''))
            lines.extend(summary + [line])
            soft = getattr(self.skills, 'soft_dates', True)
            note = types_note(result.get('dates', None), lang, soft = soft) if result.get('call', None) else None
            if note: lines.append(note)
            return '\n'.join(lines)
        elif status in _TEXTS['not_created']:
            name  = '`{}`'.format(skill) if skill else get_translation(_TEXTS['unnamed_skill'], lang)
            lines = [with_reason(_TEXTS['not_created'][status], closing.reason, lang, skill = name)]
        else:
            return super().output(ctx, closing)
        lines.extend(self.summary_lines(closing.summaries, lang))
        return '\n'.join(lines)

    def edit(self, ctx, edits):
        """ The `SKILL.md` edited by an approver : a valid manifest of the skill of the inner conversation, under the
            same name (`EditRefused` otherwise), written in its folder at once """
        name, folder = self._reviewed(ctx)
        text = edits.get(MANIFEST, None)
        if folder is None or text is None: raise EditRefused(_text('unnamed', ctx.lang))
        try:
            manifest = parse_manifest(text)
        except SkillError as e:
            raise EditRefused(_text('manifest', ctx.lang, error = e.message))
        if manifest.name != name:
            raise EditRefused(_text('edit_renamed', ctx.lang, found = manifest.name, skill = name))

        path   = os.path.join(folder, MANIFEST)
        staged = path + '.edit'
        with open(staged, 'w', encoding = 'utf-8') as file:
            file.write(text)
        os.replace(staged, path)
        logger.info('[skills] The {} of the workshop {} is edited by its approver'.format(MANIFEST, ctx.inner.id))

    def deliver(self, ctx):
        """ The skill of the inner conversation installed among the active skills (`SkillLibrary.install`), then the
            folder of the inner conversation removed : its result. Raises `DeliveryRefused` (its reason in the language
            of `ctx`) """
        lang, name = ctx.lang, ctx.inner.name
        if not name:
            taken = self._taken_skill(ctx)
            raise DeliveryRefused(_text('taken', lang, skill = taken) if taken else _text('unnamed', lang))
        folder = self._skill_folder(ctx, name)
        if folder is None: raise DeliveryRefused(_text('no_skill', lang, skill = name))
        try:
            result = self.skills.install(folder, timeout = self.test_timeout)
        except SkillError as e:
            raise DeliveryRefused(self._refusal(ctx, name, e))
        shutil.rmtree(self.workspace(ctx), ignore_errors = True)
        logger.info('[skills] The skill {} is delivered by the workshop {}'.format(name, ctx.inner.id))
        return {** result, 'tests' : 'passed'}

    ##############################
    #           Helpers          #
    ##############################

    def _active(self):
        """ The names of the active skills, usable or not (`SkillLibrary.names`) """
        return self.skills.names() if self.skills is not None else set()

    def _workshop_skills(self, ctx):
        """ The skills of the folder of the inner conversation that can be called (`SkillEntry`, in the order of their
            names) """
        workspace = self.workspace(ctx)
        if workspace is None or not os.path.isdir(workspace): return []
        skills = self.skills.catalog.skills(workspace)
        return [skills[name] for name in sorted(skills) if skills[name].usable]

    def _written_skill(self, ctx):
        """ The name of the skill written in the folder of the inner conversation (`None` : none, or several) : the
            `name` of its `SKILL.md` """
        names = manifest_names(self.workspace(ctx))
        return names[0] if len(names) == 1 else None

    def _taken_skill(self, ctx):
        """ The name of the skill written in the folder of the inner conversation when it is an active skill the inner
            conversation was not opened on (`None` : none) — the inner conversation is never named after it """
        if ctx.inner.name: return None
        skill = self._written_skill(ctx)
        return skill if skill is not None and skill in self._active() else None

    def _refusal(self, ctx, name, error):
        """ The reason of a delivery of the skill `name` refused by `SkillLibrary.install` (a `SkillError`) """
        if error.code in ('tests', 'broken'):
            output = (error.details.get('output', None) or '')[- MAX_TEST_OUTPUT :].strip()
            return _text(error.code, ctx.lang, skill = error.details.get('skill', name), output = output)
        found = self._written_skill(ctx)
        if found and found != name: return _text('renamed', ctx.lang, found = found, skill = name)
        return _text('manifest', ctx.lang, error = error.message)

    def _reviewed(self, ctx):
        """ `(name, folder)` of the skill of the inner conversation an approver reviews (`folder` : `None` before it is
            written) """
        name = ctx.inner.name or self._written_skill(ctx)
        return name, self._skill_folder(ctx, name)

    def _skill_folder(self, ctx, name):
        """ The folder of the skill `name` in the folder of the inner conversation (`None` : none) """
        workspace = self.workspace(ctx)
        if not name or workspace is None: return None
        folder = os.path.join(workspace, name)
        return folder if os.path.isfile(os.path.join(folder, MANIFEST)) else None


def _uncapitalized(text):
    """ `text` starting with a lowercase letter when it starts with a capitalized word (« La météo » → « la météo »),
        as is otherwise (an acronym, a name in code) """
    if len(text) > 1 and text[0].isupper() and text[1].islower(): return text[0].lower() + text[1 :]
    return text

def _text(key, lang, ** kwargs):
    return get_translation(_TEXTS[key], lang).format(** kwargs)
