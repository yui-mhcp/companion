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

""" Tests of `AudioEncoder`, on a tiny and randomly initialized model (raw audio only : no file, no dataset) """

import numpy as np
import pytest

keras = pytest.importorskip('keras')
pytest.importorskip('librosa')

from models.encoder.audio_encoder import AudioEncoder

pytestmark = pytest.mark.keras

RATE    = 22050
# a small spectrogram (fast to initialize), not a compiled call (slow at its first use with `torch`)
_CONFIG = {
    'rate' : RATE, 'depth' : 4, 'embedding_dim' : 8, 'flatten_type' : 'lstm', 'distance_metric' : 'euclidian',
    'max_audio_time' : 1
}

def _build(name = 'encoder', save = False, ** kwargs):
    mel_config = {'filter_length' : 256, 'win_length' : 256, 'n_mel_channels' : 20}
    return AudioEncoder(name = name, save = save, mel_config = mel_config, ** {** _CONFIG, ** kwargs})

def _embed(model, data, ** kwargs):
    return model.embed(data, run_eagerly = True, ** kwargs)

def _audio(seconds, seed = 0):
    return np.random.default_rng(seed).uniform(-1., 1., int(seconds * RATE)).astype(np.float32)

def _to_numpy(x):
    return np.asarray(keras.ops.convert_to_numpy(x))

@pytest.fixture
def model():
    return _build()

def test_the_lengths_are_in_mel_frames(model):
    assert model.input_signature.shape == (None, None, model.n_mel_channels)
    assert model.max_input_length == model.mel_fn.get_mel_length(RATE)
    assert 0 < model.min_input_length < model.max_input_length

def test_the_lengths_are_in_samples_without_mel():
    model = _build('raw', audio_format = 'audio')
    assert model.input_signature.shape == (None, None, 1)
    assert model.max_input_length == RATE

def test_embed_is_normalized_and_deterministic(model):
    # longer than `max_audio_time`
    audio = _audio(2.5)
    first, second = _embed(model, audio), _embed(model, audio)

    assert first.shape == (1, 8)
    np.testing.assert_allclose(np.linalg.norm(first, axis = -1), 1., atol = 1e-5)
    np.testing.assert_array_equal(first, second)

def test_the_whole_audio_is_embedded(model):
    audio = _audio(2.5)
    assert len(model.get_input(audio)) == model.mel_fn.get_mel_length(len(audio)) > model.max_input_length

def test_embed_does_not_depend_on_the_batch(model):
    audios  = [_audio(0.5, 0), _audio(1.7, 1), _audio(1., 2)]
    single  = np.concatenate([_embed(model, audio) for audio in audios])

    np.testing.assert_allclose(_embed(model, audios), single, atol = 1e-4)
    np.testing.assert_allclose(model.infer(audios[1], run_eagerly = True)['embedding'], single[1], atol = 1e-4)

def test_embed_accepts_processing_options(model):
    assert _embed(model, _audio(1.), normalize = False).shape == (1, 8)

def test_a_fixed_length_model_uses_the_start_of_the_audio():
    model = _build('fixed', use_fixed_length_input = True)
    audio   = _audio(2.)
    mel     = _to_numpy(model.get_audio(audio))
    np.testing.assert_array_equal(_to_numpy(model.get_input(audio)), mel[: model.max_input_length])

def test_only_the_training_crops_are_random(model):
    mel = np.arange(3 * model.max_input_length, dtype = np.float32)[:, None]

    process = model.get_dataset_config('train')['process_fn']
    starts  = set()
    for _ in range(20):
        crop, label = process(mel, 1)
        crop = _to_numpy(crop)
        assert label == 1 and len(crop) == model.max_input_length
        np.testing.assert_array_equal(np.diff(crop[:, 0]), 1.)
        starts.add(float(crop[0, 0]))
    assert len(starts) > 1

    crop, _ = model.get_dataset_config('valid')['process_fn'](mel, 1)
    np.testing.assert_array_equal(_to_numpy(crop), mel[: model.max_input_length])

def test_a_short_audio_is_not_cropped(model):
    mel = np.ones((model.max_input_length - 1, 1), dtype = np.float32)
    assert _to_numpy(model.crop_input(mel)).shape == mel.shape

def test_compile_with_the_default_loss_and_metric(model):
    model.compile()

    mel     = np.random.default_rng(0).normal(size = (4, 40, model.n_mel_channels)).astype(np.float32)
    # 2 speakers, 2 samples each
    result  = model.model.engine.test_on_batch(mel, np.array([[0, 0], [1, 1]], dtype = np.int32), return_dict = True)
    loss    = result.pop('loss')
    # its name depends on the metrics already created (`ge2e_metric_1`...)
    (metric, ) = result.values()
    assert np.isfinite(loss) and 0. <= metric <= 1.

def test_the_model_is_restored_with_its_weights():
    audio = _audio(1.)
    expected = _embed(_build('saved', save = True), audio)

    restored = AudioEncoder(name = 'saved', reload = True)
    assert restored.rate == RATE
    np.testing.assert_allclose(_embed(restored, audio), expected, atol = 1e-5)

def test_the_dict_output_is_only_asked_to_the_models_supporting_it(model):
    kwargs = {'as_dict' : True, 'use_xla' : False}
    assert model._get_call_kwargs({'normalize' : False, 'use_xla' : False}) == {'use_xla' : False}

    class _Model(keras.Model):
        def call(self, inputs, training = False, mask = None, as_dict = False):
            return {'dense' : inputs} if as_dict else inputs
    model.model = _Model()
    assert model._get_call_kwargs({'normalize' : False, 'use_xla' : False}) == kwargs
