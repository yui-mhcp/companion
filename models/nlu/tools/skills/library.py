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
    `SkillLibrary` : **the skills of an agent**, where they live and how they run — the option `skills` of a request
    (`BaseLLM.infer(skills = …)`), written once :
        - their folders (`skills_folders`) : a **repository of skills** (`repository` : its skills in `skills/`, the
          folders of its workshops in `beta/`, side by side) or a folder of skills (`directory`, its `beta/` in it) ;
        - their runner (`SkillRunner` : the `python` of their environment, their `secrets`, their `timeout`, their
          `memory_mb`) and their catalog (`SkillCatalog`, the descriptions cached in the agent : `CACHE_DIR`) ;
        - how the model writes their dates (`soft_dates` : as spoken, else ISO days only).
    One library per source and agent, shared by the process (`open`). It installs a skill among its active skills
    (`install`) and knows the folder of each workshop (`workshop_path`, `{beta}/{beta_key(inner_conv_id)}`).

    The model gives it to whatever works on the skills : the tools requiring it (`Tool.requires`, e.g. the atelier
    writing them) and each turn, as the **offer** of its skills (`SkillOffer`, `Turn.skills`) : presented by a memory
    (the skills face of the `cards` memory : deferred tools, found by reading it), else declared as tools.
"""

import os
import re
import logging
import threading

from .catalog import SkillCatalog
from .execution import MEMORY_MB, TIMEOUT, SkillRunner
from .files import content_version, copy_skill, replace_folder, skill_names
from .manifest import SkillError, read_manifest
from .tool import SkillTool, call_text, date_kinds

logger = logging.getLogger(__name__)

# the folder of the skills in a repository of skills, and the folder of its workshops (beside it, else in a folder of
# skills)
ACTIVE      = 'skills'
BETA        = 'beta'
# where an agent caches the descriptions of its skills (relative to its directory)
CACHE_DIR   = os.path.join('memory', 'skills')
# the family of the cards of the skills : the skills face of the memory, the cards of the ateliers writing them
SKILL_FAMILY    = 'skill'
# the options of a source (see the module docstring)
SOURCE_OPTIONS  = {
    'repository' : None, 'directory' : None, 'beta' : None, 'python' : None, 'secrets' : None, 'timeout' : TIMEOUT,
    'memory_mb' : MEMORY_MB, 'soft_dates' : True
}
# the options of a source naming its folders (given as a whole : one of them replaces the others)
LOCATION_KEYS   = ('repository', 'directory', 'beta')

class SkillLibrary:
    """
        Arguments : the options of its source (`SOURCE_OPTIONS`, see the module docstring), and `cache_dir`, where the
        descriptions of the skills are cached (`None` : in memory only)
    """
    _libraries  = {}
    _lock       = threading.Lock()

    def __init__(self, directory = None, *, repository = None, beta = None, python = None, secrets = None,
                 timeout = TIMEOUT, memory_mb = MEMORY_MB, soft_dates = True, cache_dir = None):
        self.directory, self.beta = skills_folders(directory, repository = repository, beta = beta)
        if self.directory is None: raise ValueError('A library of skills needs a `repository` or a `directory`')
        self.repository = _absolute(repository)
        self.python     = _absolute(python)
        self.soft_dates = soft_dates
        self.runner     = SkillRunner(self.python, timeout = timeout, secrets = _absolute(secrets), memory_mb = memory_mb)
        self.catalog    = SkillCatalog(self.directory, runner = self.runner, cache_dir = cache_dir, exclude = self.beta)

    def __repr__(self):
        return '<SkillLibrary {}>'.format(self.directory)

    @property
    def root(self):
        """ What the writers of the skills read : the repository (its documentation, the other skills), else the folder
            of the skills """
        return self.repository or self.directory

    def skills(self):
        """ `{name : SkillEntry}` : the active skills, the unusable ones included (see `SkillCatalog.skills`) """
        return self.catalog.skills()

    def names(self):
        """ The names of the active skills, usable or not (a name is taken either way), never described """
        return set(skill_names(self.directory, exclude = self.beta))

    def call_text(self, name):
        """ The call of the active skill `name` as the model writes it (`None` : none, or not usable) """
        entry = self.skills().get(name, None)
        return call_text(entry) if entry is not None and entry.usable else None

    def is_beta(self, name):
        """ Whether the folder of the skill `name` would be the folder of the workshops """
        return os.path.abspath(os.path.join(self.directory, name)) == self.beta

    def workshop_path(self, inner_conv_id):
        """ The folder of the workshop of the inner conversation `inner_conv_id` : `{beta}/{beta_key(inner_conv_id)}` (made or
            not) """
        return os.path.join(self.beta, beta_key(inner_conv_id))

    def workshop_folder(self, conv):
        """ The folder of the workshop `conv` when it exists (`None` : not an inner conversation, or no folder) """
        if conv is None or not getattr(conv, 'is_inner', False): return None
        folder = self.workshop_path(conv.id)
        return folder if os.path.isdir(folder) else None

    def tool(self, entry, ** kwargs):
        """ The `SkillTool` of the usable `entry` (`kwargs` : see `SkillTool`) """
        return SkillTool(entry, self.runner, soft_dates = self.soft_dates, ** kwargs)

    def install(self, folder, *, timeout = None):
        """
            Installs the skill of `folder` (a folder named like its skill, e.g. in a workshop) among the active skills :
            its manifest read, its tests then those of every other active skill run (a dependency installed for it may
            break another one, `timeout` : the seconds of each), then copied in place at once (`replace_folder`).
            Returns `{skill, new, version, call, dates, description, description_fr}` (`call` : how the model calls it,
            `None` : not described, `dates` : the types of its dates, see `date_kinds`). Raises a `SkillError` : the codes of `read_manifest`, `reserved` (the folder of the
            workshops), `tests` / `broken` (`details` : `{skill, output}`, the skill whose tests fail)
        """
        manifest = read_manifest(folder)
        name     = manifest.name
        if self.is_beta(name): raise SkillError('reserved', '{!r} is the folder of the workshops'.format(name))
        result   = self.runner.test(folder, timeout = timeout)
        if not result.passed:
            raise SkillError('tests', 'the tests of {} fail'.format(name), skill = name, output = result.report)
        active   = self.names()
        for other in sorted(active - {name}):
            checked = self.runner.test(os.path.join(self.directory, other), timeout = timeout)
            if not checked.passed:
                raise SkillError('broken', 'the tests of {} fail with {}'.format(other, name), skill = other, output = checked.report)

        target = os.path.join(self.directory, name)
        os.makedirs(self.directory, exist_ok = True)
        replace_folder(folder, target)
        call, dates = self._described(name)
        return {
            'skill' : name, 'new' : name not in active, 'version' : content_version(target), 'call' : call, 'dates' : dates,
            'description' : manifest.description, 'description_fr' : manifest.description_fr
        }

    def offer(self, conv = None, *, now = None, tz = None):
        """ The `SkillOffer` of a turn of `conv` at `now` (in the calendar `tz`) """
        return SkillOffer(self, conv, now = now, tz = tz)

    def _described(self, name):
        """ `(call, dates)` of the active skill `name` (`call_text`, `date_kinds`), `(None, [])` when it cannot be
            described now (its installation stands) """
        try:
            entry = self.skills().get(name, None)
            if entry is None or not entry.usable: return None, []
            return call_text(entry), date_kinds(entry)
        except Exception as e:
            logger.warning('[skills] The call of the skill {} could not be described : {!r}'.format(name, e))
            return None, []

    @classmethod
    def open(cls, skills, *, agent_dir = None):
        """ The library of the source `skills` (see `source_options`) for the agent `agent_dir` (its descriptions cached
            in it), shared by the process — `None` : no skill """
        options = source_options(skills)
        if options is None: return None
        cache_dir = os.path.join(agent_dir, CACHE_DIR) if agent_dir else None
        key = (tuple(sorted(options.items())), cache_dir)
        with cls._lock:
            if key not in cls._libraries: cls._libraries[key] = cls(** options, cache_dir = cache_dir)
            return cls._libraries[key]

    @classmethod
    def release(cls, directory = None):
        """ Forgets the libraries (whose skills are in `directory` or in a folder of it, default : all of them) """
        root = _absolute(directory)
        with cls._lock:
            for key, library in list(cls._libraries.items()):
                if root is None or library.directory == root or library.directory.startswith(root + os.sep):
                    cls._libraries.pop(key)

class SkillOffer:
    """
        The skills of a turn of `conv` : the usable active skills of the library and, in a workshop (an inner
        conversation with a folder of `beta`, see `SkillLibrary.workshop_folder`), those of its folder, marked as being
        tried — a skill of the same name replaced by its version being written. Scanned once, when it is made.

        Their tools (`tool(name)`, `tools()`) : one `SkillTool` per skill, its days read from the day of the turn
        (`now`, in the calendar `tz`), its calls recorded (`calls`). A memory presenting the skills (`present`) makes
        them deferred and may give them other names (`aliases`) — never those being tried in their workshop, always
        declared there (the agent tries a skill it was never told of : it sees it among its tools) ; else they are
        declared tools.
    """
    def __init__(self, library, conv = None, *, now = None, tz = None):
        self.library    = library
        self.now, self.tz   = now, tz

        skills = library.skills()
        self.workshop   = library.workshop_folder(conv)
        if self.workshop: skills = {** skills, ** library.catalog.skills(self.workshop)}
        # `{name : SkillEntry}` : the usable skills (in the order of their names), `{name : error}` : the others
        self.entries    = {name : skills[name] for name in sorted(skills) if skills[name].usable}
        self.invalid    = {name : entry.error for name, entry in skills.items() if not entry.usable}
        self.calls      = []
        self.presenter  = None
        # the language of the views of the skills (`None` : not shown)
        self.display_lang   = None

        self._aliases   = None
        self._tools     = {}

    @property
    def deferred(self):
        return self.presenter is not None

    def present(self, presenter, *, aliases = None):
        """ The skills presented by `presenter` (a memory) : deferred, `aliases(name)` the other names of each one — before
            any of their tools is made (`RuntimeError` otherwise : a turn offers each skill once) """
        if self._tools: raise RuntimeError('The skills of a turn are presented before their tools are made')
        self.presenter, self._aliases = presenter, aliases

    def show_displays(self, lang):
        """ The caller shows the views of the skills (their function `display`), their texts in `lang` — before any of their
            tools is made, like `present` """
        if self._tools: raise RuntimeError('The views of the skills are asked before their tools are made')
        self.display_lang = lang

    def tool(self, name):
        """ The `SkillTool` of the skill `name` (one per offer) """
        if name not in self._tools:
            entry = self.entries[name]
            tool = self.library.tool(
                entry, on_call = self.calls.append, deferred = self.deferred and not entry.beta,
                aliases = tuple(self._aliases(name)) if self._aliases is not None else (),
                display_lang = self.display_lang
            )
            tool.set_clock(self.now, self.tz)
            self._tools[name] = tool
        return self._tools[name]

    def tools(self):
        """ The tools of the skills, in the order of their names """
        return [self.tool(name) for name in self.entries]

    def vectors(self, entry, texts, model, embed):
        """ The vectors of `texts` (the texts of the skill `entry`), cached by the catalog (see `SkillCatalog.vectors`) """
        return self.library.catalog.vectors(entry, texts, model, embed)

    def surface(self):
        """ What a turn observes of its skills : `offered` (their versions), `beta`, `invalid`, `calls` """
        return {
            'offered'   : {name : entry.version for name, entry in self.entries.items()},
            'beta'      : sorted(name for name, entry in self.entries.items() if entry.beta),
            'invalid'   : dict(self.invalid),
            'calls'     : list(self.calls)
        }

def source_options(value):
    """ The options of a source of skills (`SOURCE_OPTIONS` overridden by `value`, a `dict`, or a folder of skills),
        their folders resolved — `None` : no skill (`None`, `False`, no folder) """
    if value is None or value is False or value is True: return None
    if isinstance(value, str): value = {'directory' : value}
    if not isinstance(value, dict): raise ValueError('`skills` is a `dict`, a folder or `None`, got {!r}'.format(value))
    unknown = set(value) - set(SOURCE_OPTIONS)
    if unknown: raise ValueError('Unknown option(s) of `skills` : {}'.format(sorted(unknown)))
    options = {** SOURCE_OPTIONS, ** value}
    directory, beta = skills_folders(options['directory'], repository = options['repository'], beta = options['beta'])
    if directory is None: return None
    return {
        ** options, 'directory' : directory, 'beta' : beta, 'repository' : _absolute(options['repository']),
        'python' : _absolute(options['python']), 'secrets' : _absolute(options['secrets'])
    }

def relocated_source(skills, repository, *, source = None, names = ()):
    """ The source `skills` (its options, or a folder of skills) on the repository `repository` : its folders replaced
        (`LOCATION_KEYS`), its other options kept — the repository made with the skills `names` of the folder `source`
        in its `skills/` (e.g. the skills of a scenario on a temporary repository) """
    os.makedirs(os.path.join(repository, ACTIVE), exist_ok = True)
    for name in names: copy_skill(os.path.join(source, name), os.path.join(repository, ACTIVE, name))
    options = {'directory' : skills} if isinstance(skills, str) else dict(skills or {})
    return {** {key : value for key, value in options.items() if key not in LOCATION_KEYS}, 'repository' : repository}

def skills_folders(directory = None, *, repository = None, beta = None):
    """
        `(directory, beta)` : the folder of the skills and the folder of the workshops, absolute (`directory` `None` :
        none). With a `repository`, its `skills/` and its `beta/` by default (`directory` and `beta` relative to it) ;
        else `beta` relative to `directory` (`beta/` in it by default)
    """
    if repository:
        root      = _absolute(repository)
        directory = os.path.join(root, os.path.expanduser(directory or ACTIVE))
        beta      = os.path.join(root, os.path.expanduser(beta or BETA))
    elif not directory:
        return None, None
    else:
        directory = _absolute(directory)
        beta      = os.path.join(directory, os.path.expanduser(beta or BETA))
    return os.path.abspath(directory), os.path.abspath(beta)

def beta_key(conv_id):
    """ The name of the folder of `beta` of a workshop : the id of its inner conversation (`{parent}~{name}`) as a file
        name """
    return re.sub(r'[^A-Za-z0-9_.~-]+', '-', str(conv_id)).strip('-.') or 'workshop'

def _absolute(path):
    return os.path.abspath(os.path.expanduser(path)) if path else None
