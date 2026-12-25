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

""" Tests for :mod:`bots.core.document_manager` : the uploads stored under their content id. """

import hashlib
import os

import pytest

from bots.core.document_manager import DocumentManager, QuotaExceeded

PHOTO   = b'\xff\xd8 a jpeg'
PHOTO_ID    = hashlib.sha256(PHOTO).hexdigest()


def _manager(tmp_path, max_size = 1024):
    return DocumentManager(str(tmp_path / 'users'), max_size)


def test_upload_is_stored_under_its_content_id(tmp_path, asserts):
    manager = _manager(tmp_path)
    path    = manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg')

    asserts.assert_equal('{}.jpg'.format(PHOTO_ID), os.path.basename(path))
    with open(path, 'rb') as file: asserts.assert_equal(PHOTO, file.read())
    asserts.assert_equal(path, manager.find('anna', PHOTO_ID))

def test_a_content_is_stored_once(tmp_path, asserts):
    manager = _manager(tmp_path, max_size = len(PHOTO))
    first   = manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg')
    # the same content again in the channel : the same file
    asserts.assert_equal(first, manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg'))
    # from another channel : linked in its folder, never counted twice
    second  = manager.save_upload('anna', 'c2', PHOTO_ID, PHOTO, 'jpg')

    asserts.assert_equal(os.path.join(str(tmp_path / 'users'), 'anna', 'c2', os.path.basename(first)), second)
    assert os.path.samefile(first, second)
    asserts.assert_equal(len(PHOTO), manager.get_user_total_size('anna'))
    asserts.assert_equal(second, manager.find('anna', PHOTO_ID, channel_id = 'c2'))
    assert manager.find('anna', PHOTO_ID, channel_id = 'c3') is None

def test_an_upload_is_placed_in_the_folder_of_its_channel(tmp_path, asserts):
    manager = _manager(tmp_path)
    document = manager.save_upload('anna', 'dm', PHOTO_ID, PHOTO, 'pdf', name = 'notes.pdf')

    placed = manager.place('anna', 'room-salon', PHOTO_ID)
    asserts.assert_equal(os.path.join(str(tmp_path / 'users'), 'anna', 'room-salon', PHOTO_ID, 'notes.pdf'), placed)
    asserts.assert_equal(document, manager.find('anna', PHOTO_ID, channel_id = 'dm'))
    asserts.assert_equal(placed, manager.place('anna', 'room-salon', PHOTO_ID))
    assert manager.place('pazu', 'room-salon', PHOTO_ID) is None

def test_find_is_per_user(tmp_path):
    manager = _manager(tmp_path)
    manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg')

    assert manager.find('pazu', PHOTO_ID) is None
    assert manager.find('anna', 'not-an-id') is None
    assert manager.find('anna', '../' + PHOTO_ID) is None

def test_quota(tmp_path):
    manager = _manager(tmp_path, max_size = len(PHOTO) - 1)
    with pytest.raises(QuotaExceeded):
        manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg')
    assert manager.find('anna', PHOTO_ID) is None

    # the admins are not bound by the quota
    assert manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg', is_admin = True)

def test_invalid_id_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _manager(tmp_path).save_upload('anna', 'c1', '../x', PHOTO, 'jpg')

def test_uploads_are_mapped_to_their_format(tmp_path, asserts):
    manager = _manager(tmp_path)
    path    = manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'jpg')

    asserts.assert_equal({'image' : [path]}, DocumentManager.map_files_to_format([path]))

def test_the_accepted_upload_types_keep_their_kind():
    """ The image types the protocol accepts are images, its document types text documents """
    from bots.platforms.web.protocol import DOCUMENT_TYPES, IMAGE_TYPES

    for extension in IMAGE_TYPES.values():
        assert list(DocumentManager.map_files_to_format(['x.' + extension])) == ['image']
    for extension in DOCUMENT_TYPES.values():
        assert list(DocumentManager.map_files_to_format(['x.' + extension])) == ['text']

def test_a_document_keeps_its_name(tmp_path, asserts):
    """ A document is stored in a folder of its content id, under the name of its file """
    manager = _manager(tmp_path)
    path    = manager.save_upload('anna', 'c1', PHOTO_ID, PHOTO, 'pdf', name = 'Rapport annuel.pdf')

    asserts.assert_equal(os.path.join(PHOTO_ID, 'Rapport annuel.pdf'), os.path.relpath(path, os.path.dirname(os.path.dirname(path))))
    asserts.assert_equal(path, manager.find('anna', PHOTO_ID))
    asserts.assert_equal({'id' : PHOTO_ID, 'name' : 'Rapport annuel.pdf', 'kind' : 'document'}, DocumentManager.upload_info(path))
    asserts.assert_equal(len(PHOTO), manager.get_user_total_size('anna'))
    # the same content again, under another name : stored once (linked in the other channel), its first name kept
    again = manager.save_upload('anna', 'c2', PHOTO_ID, PHOTO, 'pdf', name = 'copie.pdf')
    asserts.assert_equal(os.path.join('c2', PHOTO_ID, 'Rapport annuel.pdf'), os.path.relpath(again, os.path.dirname(os.path.dirname(os.path.dirname(path)))))
    asserts.assert_equal(len(PHOTO), manager.get_user_total_size('anna'))

def test_the_name_of_a_document(asserts):
    from bots.core.document_manager import document_name

    asserts.assert_equal('notes.txt', document_name('notes', 'txt'))
    asserts.assert_equal('page.htm', document_name('page.htm', 'html'))
    asserts.assert_equal('a b.md', document_name('a/b', 'md'))
    asserts.assert_equal('document.pdf', document_name(None, 'pdf'))
    assert len(document_name('é' * 300, 'pdf').encode('utf-8')) <= 200 and document_name('é' * 300, 'pdf').endswith('.pdf')

def test_the_info_of_an_upload(asserts):
    image = os.path.join('u', 'c', PHOTO_ID + '.jpg')
    asserts.assert_equal({'id' : PHOTO_ID, 'name' : PHOTO_ID + '.jpg', 'kind' : 'image'}, DocumentManager.upload_info(image))
    assert DocumentManager.upload_info('/x/notes.txt') is None and DocumentManager.upload_info(None) is None

def test_the_new_files_are_consumed_once_given(tmp_path):
    """ `get_new_files(pop = False)` reads the new files without consuming them : `consume_new_files` does, the files
        given and those too old to be given again """
    manager = _manager(tmp_path)
    manager._new_files[('pazu', 'room')] = [('/old.png', 0.), ('/a.jpg', 100.), ('/b.jpg', 100.), ('/later.jpg', 110.)]
    assert manager.get_new_files('pazu', 'room', pop = False, max_age = 60, now = 120.) == ['/a.jpg', '/b.jpg', '/later.jpg']

    manager.consume_new_files('pazu', 'room', ['/a.jpg', '/b.jpg'], max_age = 60, now = 120.)
    assert manager.get_new_files('pazu', 'room', pop = False) == ['/later.jpg']
    manager.consume_new_files('pazu', 'room', ['/later.jpg'])
    assert ('pazu', 'room') not in manager._new_files
