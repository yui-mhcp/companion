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

import numpy as np

from bots.core.audio import array_to_pcm, pcm_to_array, to_float, to_integer

def test_pcm_round_trip(asserts):
    audio = np.array([0., .5, -.5, 1., -1.], dtype = 'float32')

    restored = pcm_to_array(array_to_pcm(audio))

    asserts.assert_equal(np.float32, restored.dtype)
    # int16 quantization : ~3e-5 max error
    assert np.abs(restored - audio).max() < 1e-4

def test_pcm_to_array_normalizes(asserts):
    data  = np.array([0, 16384, -16384], dtype = 'int16').tobytes()
    audio = pcm_to_array(data)

    asserts.assert_equal(np.float32, audio.dtype)
    asserts.assert_equal(3, len(audio))
    assert abs(audio[1] - .5) < 1e-3

def test_pcm_to_array_truncates_odd_buffer(asserts):
    # a truncated upload must not raise : `np.frombuffer` requires a multiple of the item size
    audio = pcm_to_array(np.array([1, 2, 3], dtype = 'int16').tobytes() + b'\x00')

    asserts.assert_equal(3, len(audio))

def test_array_to_pcm_accepts_int16(asserts):
    audio = np.array([1, 2, 3], dtype = 'int16')

    asserts.assert_equal(audio.tobytes(), array_to_pcm(audio))

def test_array_to_pcm_takes_first_channel(asserts):
    audio = np.array([[0., .5], [1., 1.]], dtype = 'float32')

    asserts.assert_equal(2, len(pcm_to_array(array_to_pcm(audio))))

def test_the_integer_and_float_signals_convert_both_ways():
    audio = np.array([0, 16383, -32767], dtype = 'int16')
    assert to_float(audio).dtype == np.float32 and abs(to_float(audio)[1] - .5) < 1e-3
    assert np.array_equal(to_integer(to_float(audio)), audio)
    assert to_integer(audio) is audio
