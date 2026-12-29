# tensorplay.audio

`tensorplay.audio` is TensorPlay's audio I/O, digital signal processing (DSP),
feature extraction, augmentation, and speech/audio modeling toolkit. Its
spectral primitives (`stft`, `istft`, FFTs, and windowing) execute directly on
TensorPlay's native backends:

- **CPU**: `pocketfft` (`p10/include/pocketfft_hdronly.h`)
- **CUDA**: `cuFFT` (`p10/src/backend/cuda/SpectralKernels.cu`)

Because optional I/O codec packages vary across installations, this page
documents the verified public surface statically rather than running autodoc
over optional backends.

## Three-Tier Audio I/O Architecture

`tensorplay.audio` resolves audio decoding and metadata inspection through a
three-tier pipeline that favors native zero-dependency codecs first and falls
back cleanly for broad container coverage:

1. **Native RIFF/WAVE codec (`tensorplay._C.io`)**:
   Exposed directly via `decode_wav`, `decode_wav_batch`, `encode_wav`,
   `encode_wav_batch`, and `wav_info`, and engaged automatically by `load()`,
   `save()`, and `info()` for `.wav` / `.wave` files when compiled into the
   extension. Supports byte-arithmetic partial seeks (`frame_offset`,
   `num_frames`), parallel batch decoding/encoding, and 8/16/24/32-bit PCM.
2. **Optional file backends (`soundfile` → `scipy`)**:
   Managed via `check_available()`, `list_audio_backends()`,
   `get_audio_backend()`, and `set_audio_backend(backend)` (where `backend` is
   `"soundfile"`, `"scipy"`, or `None` to restore auto-detection). When
   `normalize=True`, integer PCM reads (`PCM_16`, `PCM_24`, `PCM_32`) pass
   through a fused C++ kernel that scales and transposes
   `(Time, Channels) -> (Channels, Time)` in a single pass.
3. **FFmpeg / PyAV container fallback**:
   Containers that `libsndfile` cannot open (such as `.mp4`, `.m4a`, `.aac`,
   and `.webm`) automatically fall back to PyAV (`av`) when installed.

## Top-Level API

### File I/O & Metadata

| Function / Type | Signature & Behavior |
| --- | --- |
| `load` | `load(filepath, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None) -> tuple[Tensor, int]` — loads a waveform tensor (`[C, T]` when `channels_first=True`, else `[T, C]`) and its integer sample rate. |
| `save` | `save(filepath, src, sample_rate, channels_first=True, format=None) -> None` — writes a waveform tensor (`[C, T]` by default) to disk. |
| `info` | `info(filepath, format=None, buffer_size=4096) -> AudioMetaData \| None` — reads container metadata without decoding the full waveform. |
| `AudioMetaData` | `namedtuple("AudioMetaData", ["sample_rate", "num_frames", "num_channels", "bits_per_sample", "encoding"])`. |

### Native In-Memory WAV Codecs

| Function | Signature & Behavior |
| --- | --- |
| `encode_wav` | `encode_wav(data, sample_rate, bits=16) -> Tensor` — encodes a `float32` `[C, T]` tensor into a 1-D `uint8` RIFF/WAVE payload (`bits` in `{8, 16, 24, 32}`). |
| `encode_wav_batch` | `encode_wav_batch(data, sample_rate, bits=16) -> list[Tensor]` — encodes a sequence of waveforms in parallel. |
| `decode_wav` | `decode_wav(data, frame_offset=0, num_frames=-1) -> tuple[Tensor, int]` — decodes WAV bytes into `([C, T] float32, sample_rate)`. |
| `decode_wav_batch` | `decode_wav_batch(data, frame_offset=0, num_frames=-1) -> list[tuple[Tensor, int]]` — decodes a sequence of WAV byte tensors in parallel in input order. |
| `wav_info` | `wav_info(data) -> tuple[int, int, int, int, int]` — parses WAV bytes into `(sample_rate, frames, channels, bits, encoding)` where `encoding` is the WAV format tag (`1`=PCM, `3`=float, `6`=A-law, `7`=u-law). |

### Backend Discovery & Selection

- `check_available() -> bool` — returns `True` if `soundfile` or `scipy` is installed.
- `list_audio_backends() -> list[str]` — returns installed backends in priority order (`["soundfile", "scipy"]`).
- `get_audio_backend() -> str | None` — returns the active backend name (or `None` if neither optional package is installed).
- `set_audio_backend(backend: str | None)` — pins `"soundfile"` or `"scipy"` (raising `ValueError` for unknown names or `ImportError` if uninstalled), or resets to auto-detection with `None`.

## Examples

### Feature extraction with `MelSpectrogram` and `AmplitudeToDB`

```python
import tensorplay as tp
import tensorplay.audio.transforms as AT

# 1 second of 16 kHz mono audio, layout [Channels, Time]
waveform = tp.randn(1, 16_000)

mel_spec = AT.MelSpectrogram(
    sample_rate=16_000,
    n_fft=400,
    hop_length=160,
    n_mels=80,
)
to_db = AT.AmplitudeToDB(stype="power")

log_mel = to_db(mel_spec(waveform))  # shape: [1, 80, 101]
print(log_mel.shape)
```

### Zero-dependency in-memory WAV round-trip

```python
import tensorplay as tp
import tensorplay.audio as ta

waveform = tp.sin(tp.linspace(0.0, 20.0, 1600)).unsqueeze(0)  # [1, 1600] float32
wav_bytes = ta.encode_wav(waveform, sample_rate=16_000, bits=16)
sr, frames, channels, bits, enc = ta.wav_info(wav_bytes)
decoded, out_sr = ta.decode_wav(wav_bytes)

assert out_sr == sr == 16_000 and decoded.shape == (channels, frames)
```

## Submodules

- {mod}`tensorplay.audio.transforms` — 36 composable `nn.Module` transforms:
  - **Spectral & cepstral**: `Spectrogram`, `InverseSpectrogram`, `MelScale`,
    `InverseMelScale`, `MelSpectrogram`, `MFCC`, `LFCC`, `AmplitudeToDB`,
    `GriffinLim`, `SpectralCentroid`, `ComputeDeltas`, `SlidingWindowCmn`.
  - **Resampling, filtering & effects**: `Resample`, `Convolve`, `FFTConvolve`,
    `Preemphasis`, `Deemphasis`, `Fade`, `Vol`, `Loudness`, `Vad`,
    `MuLawEncoding`, `MuLawDecoding`, `TimeStretch`, `PitchShift`, `Speed`,
    `SpeedPerturbation`, `AddNoise`.
  - **Augmentation, beamforming & loss**: `SpecAugment`, `FrequencyMasking`,
    `TimeMasking`, `PSD`, `MVDR`, `SoudenMVDR`, `RTFMVDR`, `RNNTLoss`.
- {mod}`tensorplay.audio.functional` — functional DSP primitives (`spectrogram`,
  `inverse_spectrogram`, `melscale_fbanks`, `linear_fbanks`, `create_dct`,
  `resample`, `griffinlim`, `phase_vocoder`, `pitch_shift`, `detect_pitch_frequency`,
  `lfilter`, `filtfilt`, biquad filters, `convolve`, `fftconvolve`,
  `forced_align`, `merge_tokens`, `rnnt_loss`, `edit_distance`,
  `mvdr_weights_souden`, `mvdr_weights_rtf`, `apply_beamforming`,
  `frechet_distance`).
- {mod}`tensorplay.audio.models` — speech, TTS, and source-separation models:
  - **Self-supervised & ASR**: `Wav2Vec2Model` (`wav2vec2_base`,
    `wav2vec2_large`, `wav2vec2_large_lv60k`, `wav2vec2_xlsr_300m/1b/2b`),
    `HuBERTPretrainModel` (`hubert_base/large/xlarge`), `wavlm_base/large`,
    `Conformer`, `Emformer`, `RNNT` / `RNNTBeamSearch` (`emformer_rnnt_base`),
    `DeepSpeech`, `Wav2Letter`.
  - **TTS, separation & quality**: `Tacotron2`, `WaveRNN`, `ConvTasNet`,
    `HDemucs` (`hdemucs_low/medium/high`), `SquimObjective`, `SquimSubjective`.
- {mod}`tensorplay.audio.datasets` — 22 standard audio datasets (`LIBRISPEECH`,
  `LibriSpeechBiasing`, `LibriLightLimited`, `COMMONVOICE`, `SPEECHCOMMANDS`,
  `VCTK_092`, `DR_VCTK`, `LJSPEECH`, `LIBRITTS`, `TEDLIUM`, `GTZAN`, `MUSDB_HQ`,
  `LibriMix`, `CMUDict`, `CMUARCTIC`, `VoxCeleb1Identification`,
  `VoxCeleb1Verification`, `FluentSpeechCommands`, `IEMOCAP`, `Snips`,
  `QUESST14`, `YESNO`).
- {mod}`tensorplay.audio.compliance` — Kaldi-compatible feature extractors
  (`tensorplay.audio.compliance.kaldi`: `fbank`, `mfcc`, `spectrogram`,
  `get_mel_banks`, `mel_scale`, `vtln_warp_freq`).
- {mod}`tensorplay.audio.utils` — shared download and asset helpers.

## Trade-offs, Caveats & Failure Modes

- **Channel layout convention**: `load()` and `save()` default to
  `channels_first=True` (`[Channels, Time]`), matching `tensorplay.audio`
  transforms and 1-D convolutions. Pass `channels_first=False` when
  interoperating with `[Time, Channels]` buffers.
- **Normalization vs native integer PCM**: `load(..., normalize=True)` returns
  `float32` scaled to `[-1.0, 1.0]`. Set `normalize=False` to preserve raw
  integer sample widths (note that the native RIFF/WAVE shortcut requires
  `normalize=True`, so `normalize=False` routes through `soundfile` or `scipy`).
- **Missing backend `ImportError`**: Calling `load()` on non-WAV formats (or
  `save()` without an optional backend) raises `ImportError` when neither
  `soundfile` nor `scipy` is installed; install `soundfile` (and optionally
  `av` for MP4/M4A/AAC/WebM) for full container support.
- **Direct native codecs (`decode_wav` / `encode_wav`)**: Raise `ImportError`
  if the build was compiled without `tensorplay._C.io`.

## See Also

- {doc}`fft` — core 1-D/N-D FFT routines (`pocketfft` on CPU, `cuFFT` on CUDA)
- {doc}`signal` — window functions (`tensorplay.signal.windows`)
- {doc}`data` — `DataLoader` and custom collation for variable-length audio batches
