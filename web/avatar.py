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
    The 3D avatar of a deployment : a folder out of the repository (`AVATAR_DIR` of the gateway), like its icon. Standard
    library only.

    The folder holds the models, their animations, and `avatar.json`, which names them :

        {
          "outfit"  : "forest",                     // the default one (else the first)
          "decor"   : "clearing",                   // the default decor of the panel (`DECORS`)
          "icon"    : "icon.png",                   // optional : its face, the icon of an app without its own (square, 512 px)
          "outfits" : [{
            "id"        : "forest",
            "label"     : {"en" : "Forest", "fr" : "Forêt"},        // or a plain text
            "model"     : "outfits/forest.vrm",     // a VRM 1.0
            "portrait"  : "portraits/forest.webp",  // shown in the settings and while the model loads
            "arms"      : 10,                       // how far (degrees) a wide dress keeps the arms
            "headroom"  : 0.1                       // the height (m) of a hat above the head
          }],
          "motions" : {"idle" : "motions/idle.vrma", "talk" : "motions/talk.vrma"}      // VRM animations
        }

    Only the files it names are served, each under a url holding the digest of its content (`/avatar/<digest>/<path>`) :
    a client keeps them for good and asks a new url for a new file. A file with a `.gz` beside it is sent compressed.
"""

import os
import re
import json
import hashlib

PREFIX  = '/avatar/'
CONFIG  = 'avatar.json'
# the decors drawn by `static/js/avatar/decors.js`
DECORS  = ('clearing', 'dawn', 'snow', 'studio')
MOTIONS = ('idle', 'talk')
TYPES   = {'.vrm' : 'model/gltf-binary', '.vrma' : 'model/gltf-binary', '.webp' : 'image/webp', '.png' : 'image/png'}

_ID_RE  = re.compile(r'^[a-z0-9][a-z0-9-]*$')

def load_avatar(directory = None, lang = 'en'):
    """
        The avatar of the folder `directory` : `{config, files, icon}`, `config` what the page gets (the urls, the labels
        in the language `lang`), `files` the served ones, `{url : path}`, and `icon` the path of its icon (`None` : it
        has none), served by the app (`icon_asset`). `None` without folder, a `ValueError` for an
        invalid one (read once, at startup)
    """
    if not directory: return None
    root = os.path.realpath(directory)
    try:
        with open(os.path.join(root, CONFIG), 'r', encoding = 'utf-8') as file: infos = json.load(file)
    except (OSError, ValueError) as e:
        raise ValueError('The avatar {} has no valid {} : {}'.format(directory, CONFIG, e))

    files = {}
    def find(name):
        path = os.path.realpath(os.path.join(root, str(name)))
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            raise ValueError('The avatar names {!r}, not a file of {}'.format(name, directory))
        return path

    def url(name, * types):
        path = find(name)
        if os.path.splitext(path)[1].lower() not in types:
            raise ValueError('The file {!r} of the avatar is not one of {}'.format(name, ', '.join(types)))
        with open(path, 'rb') as file: digest = hashlib.file_digest(file, 'sha256') if hasattr(hashlib, 'file_digest') \
            else hashlib.sha256(file.read())
        served = '{}{}/{}'.format(PREFIX, digest.hexdigest()[:16], os.path.relpath(path, root).replace(os.sep, '/'))
        files[served] = path
        return served

    try:
        outfits = [_outfit(outfit, url, lang) for outfit in infos['outfits']]
        motions = {name : url(infos['motions'][name], '.vrma') for name in MOTIONS}
        icon    = find(infos['icon']) if infos.get('icon', None) else None
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError('The {} of the avatar {} is incomplete : {!r}'.format(CONFIG, directory, e))

    ids = [outfit['id'] for outfit in outfits]
    if not ids or len(set(ids)) != len(ids): raise ValueError('The outfits of an avatar are distinct, at least one : {}'.format(ids))
    outfit, decor = infos.get('outfit', ids[0]), infos.get('decor', DECORS[0])
    if outfit not in ids: raise ValueError('Unknown outfit {!r} (available : {})'.format(outfit, ', '.join(ids)))
    if decor not in DECORS: raise ValueError('Unknown decor {!r} (available : {})'.format(decor, ', '.join(DECORS)))

    return {
        'config'    : {'outfit' : outfit, 'decor' : decor, 'decors' : list(DECORS), 'outfits' : outfits, 'motions' : motions},
        'files'     : files,
        'icon'      : icon
    }

def _outfit(infos, url, lang):
    if not _ID_RE.match(infos['id']): raise ValueError('Invalid id of an outfit : {!r}'.format(infos['id']))
    label = infos.get('label', infos['id'])
    if isinstance(label, dict): label = label.get(lang) or label.get('en') or infos['id']
    return {
        'id'    : infos['id'],
        'label' : str(label),
        'model' : url(infos['model'], '.vrm'),
        'portrait'  : url(infos['portrait'], '.webp', '.png'),
        'arms'  : float(infos.get('arms', 6)),
        'headroom'  : float(infos.get('headroom', 0))
    }
