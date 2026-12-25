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
    `open(name)` when several faces open things (`CardMemoryBase.open_kinds`, e.g. the skills and the documents) : the
    first face opening `name` gives its result (`open_special`, in the order of the faces), else the tool tells why
    nothing does. Its texts depend on what the configuration opens, never on what there is to open now : the prefix of
    the prompt does not move when a skill or a document arrives. A face opening alone keeps its own tool (e.g.
    `open(document)`, `documents/tools.py`). Offered by `CardMemory.get_tools`.
"""

from utils.translation import Translation, get_translation
from ....tools import Tool

# the texts by what the configuration opens : `skills` alone, or `documents_skills`
DESCRIPTIONS    = {
    'skills'    : Translation(
        fr = "Ouvre une de tes compétences : rend son schéma (comment l'appeler), son mode d'emploi et la fiche de sa création.",
        en = 'Opens one of your skills: returns its schema (how to call it), its documentation and the card of its creation.'
    ),
    'documents_skills'  : Translation(
        fr = "Ouvre un de tes documents ou une de tes compétences. Un document rend ta fiche de lecture (ce que tu en as retenu, et les noms de ses autres fiches, à lire avec `read`), un dossier (`'projets/'`) son contenu, une compétence son schéma et son mode d'emploi. À appeler dès qu'on te parle d'un document ou qu'on t'en envoie un.",
        en = "Opens one of your documents or one of your skills. A document returns your reading card of it (what you remembered of it, and the names of its other cards, to read with `read`), a folder (`'projects/'`) its content, a skill its schema and its documentation. To call as soon as someone talks to you about a document or sends you one."
    )
}
PARAMETERS      = {
    'skills'    : Translation(
        fr = "le nom de la compétence, tel que `read('skills')` le donne",
        en = "the name of the skill, as `read('skills')` gives it"
    ),
    'documents_skills'  : Translation(
        fr = "le nom d'un document (ex. « rapport.pdf », la casse, les accents et l'extension sont libres), d'un dossier ou d'une compétence (son nom, tel que `read('skills')` le donne)",
        en = "the name of a document (e.g. \"report.pdf\", case, accents and extension are free), of a folder or of a skill (its name, as `read('skills')` gives it)"
    )
}
UNKNOWN         = {
    'skills'    : Translation(
        fr = "Tu n'as aucune compétence nommée « {name} ». `read('skills')` les liste.",
        en = "You have no skill named \"{name}\". `read('skills')` lists them."
    ),
    'documents_skills'  : Translation(
        fr = "Tu n'as ni document ni compétence nommés « {name} ».", en = 'You have no document nor skill named "{name}".'
    )
}

class OpenTool(Tool):
    """ `open(name)` : see the module docstring. `kinds` : what the faces open (`open_kinds`) """
    name    = 'open'

    def __init__(self, memory, turn, kinds):
        self.key = open_key(kinds)
        super().__init__(description = DESCRIPTIONS[self.key], parameters = {'name' : PARAMETERS[self.key]})
        self.memory = memory
        self.turn   = turn

    def call(self, name: str) -> str:
        text = self.memory.open_special(self.turn, name)
        if text is not None: return text
        return get_translation(UNKNOWN[self.key], self.memory.text_lang).format(name = str(name).strip())

def open_key(kinds):
    """ The key of the texts of `open` for what the faces open """
    return 'documents_skills' if 'documents' in kinds else 'skills'
