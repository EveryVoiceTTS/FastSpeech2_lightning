"""Types used by the fs2 synthesis API (see fs2.text_to_spec and fs2.unbatch).

Deliberately light: torch is only imported for type checking.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from everyvoice.synthesis import Utterance as BaseUtterance

if TYPE_CHECKING:
    import torch


@dataclass
class SynthesisInput:
    """One text to synthesize, with its own settings.

    Attributes:
        text: the text to synthesize
        speaker: None means the call's default_speaker
        language: None means the call's default_language
        basename: the basename of its output files; None means a slug of its text
    """

    text: str
    speaker: str | None = None
    language: str | None = None
    basename: str | None = None


@dataclass
class SynthesisBatch:
    """The model's outputs for one batch of input chunks, still padded.

    Attributes:
        outputs: the model's forward() outputs, e.g. outputs[output_key] is the
            [B, T (frames), K (mel bands)] spectrogram batch, "tgt_lens" the
            number of frames of each item, "duration_rounded" the number of frames
            of each input token
        inputs: the model's input batch, with the metadata needed downstream:
            "raw_text", "basename", "speaker", "language", "index",
            "chunk_index", "is_last_input_chunk", "space_after", and "src_lens",
            the number of input tokens of each item
        output_key: the key of the spectrogram in outputs ("postnet_output", or
            "output" for models without a postnet)
        space_token: the model's token id for " ", which separates the chunks of
            a text when they are combined
        wavs: after fs2.spec_to_wav(), the waveforms, [B, C (channels),
            T (samples)], still padded, on the CPU; None before
        wav_lens: after fs2.spec_to_wav(), the number of samples of each item
        sample_rate: after fs2.spec_to_wav(), the sample rate of wavs
    """

    outputs: dict[str, Any]
    inputs: dict[str, Any]
    output_key: str
    space_token: int
    wavs: "torch.Tensor | None" = None
    wav_lens: "torch.Tensor | None" = None
    sample_rate: int | None = None

    def __len__(self) -> int:
        return len(self.inputs["basename"])


@dataclass
class Utterance(BaseUtterance):
    """One synthesized chunk of input text, without padding.

    Has all the attributes of everyvoice.synthesis.Utterance, plus:

    Attributes:
        spec: the spectrogram, [K (mel bands), T (frames)], the same layout as the
            spec files written by EveryVoice
        tokens: the input token ids, [N (tokens)]
        durations: the number of frames of each input token, [N (tokens)];
            durations.sum() == spec.size(-1)
        space_token: the model's token id for " "
        wav: the waveform, [C (channels), T (samples)], if fs2.spec_to_wav() was
            applied before fs2.unbatch(); None otherwise
        sample_rate: the sample rate of wav, or None
    """

    spec: "torch.Tensor"
    tokens: "torch.Tensor"
    durations: "torch.Tensor"
    space_token: int
    wav: "torch.Tensor | None" = None
    sample_rate: int | None = None
