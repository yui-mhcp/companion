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
    `DocumentManager` : the files of the users of a bot, `{path}/{user_id}/{channel_id}/…`, within a quota per user.

    The **uploads** are stored under their content id (the sha-256 of their content, see
    `bots.platforms.web.protocol`) : an image as `{id}.{extension}`, a document in a folder of its own,
    `{id}/{name of its file}` — its name kept for the agent that reads it (`upload_info`). An upload lives in
    the folder of each channel it was sent in (`place` : a hard link of the first copy), so that what a channel shows
    is in its folder (e.g. the files of a room, served to its members), and counts once in the quota.
"""

import os
import re
import glob
import time
import shutil
import logging

from .events import DOCUMENT, IMAGE

# the id of an upload : the sha-256 of its content (see `bots.platforms.web.protocol`)
_file_id_re = re.compile(r'^[0-9a-f]{64}$')

_audio_formats  = ('wav', 'mp3', 'flac', 'opus', 'ogg')
_image_formats  = ('gif', 'png', 'jpeg', 'jpg', 'webp')
_video_formats  = ('mp4', 'mov', 'ovg', 'avi')


# the spellings of a same extension (the name of a document keeps its own)
_SAME_EXTENSIONS    = {'htm' : 'html', 'jpeg' : 'jpg', 'markdown' : 'md'}
_PARTIAL    = '.part'
_MAX_NAME_BYTES = 200

logger = logging.getLogger(__name__)

class QuotaExceeded(Exception):
    """ The user has no room left for a new file """

class DocumentManager:
    def __init__(self, path, max_size_per_user):
        self.path   = path
        self.max_size_per_user = max_size_per_user
        
        # the files of each `(user, channel)` not given to the model yet : `[(path, time saved)]`
        self._new_files  = {}
    
    def get_user_files(self, user_id, *, channel_id = None, return_dict = False):
        """ The files of `user_id` (in `channel_id` only, when given) : a list, or `{kind : [path]}` with `return_dict`
            (see `map_files_to_format`) """
        files = glob.glob(os.path.join(self.path, user_id, channel_id or '**', '*'), recursive = True)
        return self.map_files_to_format(files) if return_dict else files

    def get_new_files(self, user_id, channel_id, return_dict = False, pop = True, *, max_age = None, now = None):
        """ The files `user_id` sent in `channel_id` not given to the model yet (consumed with `pop`) : those of its
            message, and those of its earlier messages left without answer (e.g. a picture posted before calling the
            agent) — at most `max_age` seconds old (`None` : any) """
        if pop:
            files   = self._new_files.pop((user_id, channel_id), [])
        else:
            files   = self._new_files.get((user_id, channel_id), [])

        if max_age is not None:
            now   = now if now is not None else time.time()
            files = [(path, saved) for path, saved in files if now - saved <= max_age]
        files = list(dict.fromkeys(path for path, _ in files))
        return self.map_files_to_format(files) if return_dict else files
    
    def consume_new_files(self, user_id, channel_id, files, *, max_age = None, now = None):
        """ The files `files` of `user_id` in `channel_id` given to the model (see `get_new_files(pop = False)`) : no
            longer new — nor those older than `max_age` seconds (`None` : kept), never given now """
        key, files = (user_id, channel_id), set(files or ())
        now  = now if now is not None else time.time()
        left = [
            (path, saved) for path, saved in self._new_files.get(key, [])
            if path not in files and (max_age is None or now - saved <= max_age)
        ]
        if left: self._new_files[key] = left
        else: self._new_files.pop(key, None)

    def get_user_total_size(self, user_id):
        """ The size of the files of `user_id`, a file linked in several channels counted once """
        sizes = {}
        # files only : the recursive glob also lists the channel directories
        for f in self.get_user_files(user_id):
            if not os.path.isfile(f): continue
            stat = os.stat(f)
            sizes[(stat.st_dev, stat.st_ino)] = stat.st_size
        return sum(sizes.values())

    def find(self, user_id, file_id, *, channel_id = None):
        """ The path of the upload `file_id` of `user_id` (stored by `save_upload`) — in the folder of `channel_id`
            when given —, or `None` """
        if not isinstance(file_id, str) or not _file_id_re.match(file_id): return None

        user_dir = os.path.join(self.path, user_id)
        if channel_id is not None: user_dir = os.path.join(user_dir, channel_id)
        files = [
            f for f in (
                glob.glob(os.path.join(user_dir, '**', file_id + '.*'), recursive = True)
                + glob.glob(os.path.join(user_dir, '**', file_id, '*'), recursive = True)
            )
            if not f.endswith(_PARTIAL) and os.path.isfile(f)
        ]
        return files[0] if files else None

    def place(self, user_id, channel_id, file_id):
        """ The path of the upload `file_id` of `user_id` in the folder of `channel_id` : linked there from another
            channel of the user when it is not in it yet (a copy when it cannot be linked). `None` : no such upload.
            Blocking (a file written at most) """
        channel = channel_id or 'cli'
        path = self.find(user_id, file_id, channel_id = channel)
        if path is not None: return path
        source = self.find(user_id, file_id)
        if source is None: return None

        # the same layout : `{id}.{ext}`, or `{id}/{name}` for a document
        name = os.path.basename(source)
        relative = os.path.join(file_id, name) if os.path.basename(os.path.dirname(source)) == file_id else name
        path = os.path.join(self.path, user_id, channel, relative)
        os.makedirs(os.path.dirname(path), exist_ok = True)
        tmp  = path + _PARTIAL
        try:
            os.link(source, tmp)
        except OSError as e:
            logger.info('The upload {} is copied (no link) : {}'.format(file_id, e))
            shutil.copyfile(source, tmp)
        os.replace(tmp, path)
        return path

    def save_upload(self, user_id, channel_id, file_id, data, extension, *, name = None, is_admin = False):
        """
            Store an upload under its content id : an image as `{file_id}.{extension}`, a
            document (any other extension) as `{file_id}/{name}` (`name` : the name of its file,
            given the extension `extension` when it has another one ; default `document`). A
            content already stored is never written twice (nor counted twice in the quota, its
            first name kept : linked in the folder of `channel_id`, see `place`), and two different
            contents never share a path. Blocking : call it off the event loop

            Return :
                - path  : the path of the stored file
            Raises a `QuotaExceeded` when the user has no room left for it (admins excepted)
        """
        if not _file_id_re.match(file_id):
            raise ValueError('Invalid file id : {!r}'.format(file_id))

        existing = self.place(user_id, channel_id, file_id)
        if existing is not None: return existing

        if not is_admin and self.get_user_total_size(user_id) + len(data) > self.max_size_per_user:
            raise QuotaExceeded('{} has no room left for {} bytes'.format(user_id, len(data)))

        directory   = os.path.join(self.path, user_id, channel_id or 'cli')
        if extension.lower() in _image_formats:
            path = os.path.join(directory, '{}.{}'.format(file_id, extension))
        else:
            path = os.path.join(directory, file_id, document_name(name, extension))
        os.makedirs(os.path.dirname(path), exist_ok = True)

        # written aside then renamed : a concurrent `find` never sees a partial file
        tmp  = path + _PARTIAL
        with open(tmp, 'wb') as file: file.write(data)
        os.replace(tmp, path)
        return path

    async def save_attachments(self, user_id, channel_id, files, *, is_admin = False):
        directory   = os.path.join(self.path, user_id, channel_id or 'cli')
        current_size    = self.get_user_total_size(user_id)
        
        if current_size == 0:
            os.makedirs(directory, exist_ok = True)
        
        saved, rejected = [], []
        for file in files:
            filepath = os.path.join(directory, file.filename)
            # only a file actually present on disk is registered as a `new` attachment : a
            # rejected file (over quota) is never written, so registering it would hand the
            # next turn's `get_new_files` a path that does not exist
            if os.path.exists(filepath):
                self._new_files.setdefault((user_id, channel_id), []).append((filepath, time.time()))
            elif is_admin or current_size + file.size <= self.max_size_per_user:
                await file.save(filepath)
                self._new_files.setdefault((user_id, channel_id), []).append((filepath, time.time()))
                saved.append(filepath)
                current_size += file.size
            else:
                rejected.append(file)
        
        return saved, rejected

    @staticmethod
    def upload_info(path):
        """ `{id, name, kind}` of the stored upload `path` (`kind` : `image` or `document`), `None` when it is not
            an upload """
        if not isinstance(path, str): return None
        name    = os.path.basename(path)
        folder  = os.path.basename(os.path.dirname(path))
        stem, extension = os.path.splitext(name)
        if _file_id_re.match(folder):
            return {'id' : folder, 'name' : name, 'kind' : DOCUMENT}
        elif _file_id_re.match(stem):
            kind = IMAGE if extension.lower().lstrip('.') in _image_formats else DOCUMENT
            return {'id' : stem, 'name' : name, 'kind' : kind}
        return None

    @staticmethod
    def map_files_to_format(files):
        """ `{kind : [path]}` of `files` by their extension : `image`, `audio`, `video`, else `text` """
        files_dict = {}
        for f in files:
            ext = f.rpartition('.')[2].lower()
            if ext in _image_formats:
                files_dict.setdefault('image', []).append(f)
            elif ext in _audio_formats:
                files_dict.setdefault('audio', []).append(f)
            elif ext in _video_formats:
                files_dict.setdefault('video', []).append(f)
            else:
                files_dict.setdefault('text', []).append(f)
        return files_dict

def document_name(name, extension):
    """ The name of the file of a stored document : `name` without separator nor control character (`document`
        when empty), with the extension `extension`, within the limit of a file name """
    name = re.sub(r'[\x00-\x1f/\\]+', ' ', str(name or '')).strip().strip('.') or 'document'
    stem, current = os.path.splitext(name)
    current = current.lower().lstrip('.')
    if _SAME_EXTENSIONS.get(current, current) != _SAME_EXTENSIONS.get(extension.lower(), extension.lower()):
        stem, current = name, extension
    # within the limit of a file name (in bytes), its extension kept
    while len('{}.{}'.format(stem, current).encode('utf-8')) > _MAX_NAME_BYTES: stem = stem[:-1]
    return '{}.{}'.format(stem.rstrip() or 'document', current)
