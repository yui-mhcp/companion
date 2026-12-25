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
    The **tree** of the documents of an agent : a real folder, `{directory}/documents/`, where its owner drops what
    they want and where the attachments are copied (`documents/<conversation>/<name of the file>`) — the folder
    on disk and the attachments are one and the same thing. Pure file operations : the hash of a file, the walk
    of the tree (its documents, the hidden files and the partial copies skipped), the copy of an attachment
    (written aside then renamed : a walk never sees a partial file).
"""

import os
import re
import hashlib

from .parsing import DOCUMENT_EXTENSIONS

# `{directory}/{DOCUMENTS_DIR}` : the tree of the documents of the agent
DOCUMENTS_DIR   = 'documents'

_PARTIAL    = '.part'

def tree_root(directory):
    """ The tree of the agent `directory` (`None` : an in-memory agent) """
    return os.path.join(directory, DOCUMENTS_DIR) if directory else None

def file_sha(path, chunk = 1 << 20):
    """ The SHA-256 of the file `path` (hex) """
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''): digest.update(block)
    return digest.hexdigest()

def is_document(path):
    """ Whether `path` is a document (its extension, see `parsing.DOCUMENT_EXTENSIONS`) """
    return os.path.splitext(str(path))[1].lower().lstrip('.') in DOCUMENT_EXTENSIONS

def safe_name(name):
    """ A file or folder name without separator nor control character (`'document'` when empty) """
    name = re.sub(r'[\x00-\x1f/\\]+', ' ', str(name or '')).strip().strip('.')
    return name or 'document'

def walk(root):
    """ The relative paths (`/`-separated, sorted) of the documents of the tree `root` (none without it) """
    if not root or not os.path.isdir(root): return []
    paths = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
        for name in files:
            if name.startswith('.') or name.endswith(_PARTIAL) or not is_document(name): continue
            paths.append(os.path.relpath(os.path.join(folder, name), root).replace(os.sep, '/'))
    return sorted(paths)

def copy_into(source, root, path):
    """ Copies the file `source` to `{root}/{path}` (replaced if it exists), written aside then renamed """
    target = os.path.join(root, * path.split('/'))
    os.makedirs(os.path.dirname(target), exist_ok = True)
    partial = target + _PARTIAL
    with open(source, 'rb') as src, open(partial, 'wb') as dst:
        for block in iter(lambda: src.read(1 << 20), b''): dst.write(block)
    os.replace(partial, target)
    return target

def absolute(root, path):
    """ The file of the relative `path` in the tree `root` """
    return os.path.join(root, * path.split('/'))
