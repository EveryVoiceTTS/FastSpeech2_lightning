"""
To run just this test: pytest path/to/test_cli.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pytest
import typer
from everyvoice.config.shared_types import ContactInformation
from everyvoice.config.text_config import TextConfig
from everyvoice.config.type_definitions import (
    DatasetTextRepresentation,
    TargetTrainingTextRepresentationLevel,
)
from everyvoice.tests.preprocessed_audio_fixture import PreprocessedAudioFixture
from everyvoice.tests.stubs import TEST_DATA_DIR, flatten_log, mute_logger, temp_chdir
from everyvoice.utils import generic_psv_filelist_reader
from typer.testing import CliRunner

from ..cli.check_data import check_data_command
from ..cli.check_data_heavy import check_data_from_filelist
from ..cli.cli import app
from ..config import FastSpeech2Config
from ..core import synthesize as core_synthesize
from ..core.synthesize import get_text_split_params
from ..core.synthesize import prepare_data as prepare_synthesize_data
from ..core.synthesize import validate_data_keys_with_model_keys
from ..model import FastSpeech2
from ..type_definitions_heavy import Stats, StatsInfo

CONTACT = ContactInformation(
    contact_name="Test Runner", contact_email="info@everyvoice.ca"
)


class TestSynthesize:

    @pytest.fixture(autouse=True)
    def setup_runner(self):
        self.runner = CliRunner()

    def test_help(self):
        result = self.runner.invoke(app, ["synthesize", "--help"])
        assert "synthesize [OPTIONS]" in result.stdout

    def test_no_model(self):
        result = self.runner.invoke(app, ["synthesize"])
        assert "Usage:" in result.output

    def test_filelist_and_text(self):
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            test = tmpdir / "test.psv"
            test.touch()
            model = tmpdir / "model"
            model.touch()
            result = self.runner.invoke(
                app,
                (
                    "synthesize",
                    "--filelist",
                    str(test),
                    "--text",
                    "BAD",
                    str(model),
                ),
            )
            assert result.exit_code != 0
            assert (
                "Got arguments for both --text and --filelist, which are mutually exclusive."
                in flatten_log(result.output)
            )

    def test_no_filelist_nor_text(self):
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            model = tmpdir / "model"
            model.touch()
            result = self.runner.invoke(app, ("synthesize", str(model)))
            assert result.exit_code != 0
            assert "You must define either --text or --filelist" in flatten_log(
                result.output
            )

    def mock_synthesis(self, *_args, **_kwargs):
        print(_kwargs["model"].config)

    def test_config_args(self, stubbed_model):
        """
        Tests the -c flag with 'everyvoice synthesize'
        """
        with TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            _, spec_model_path = stubbed_model

            with temp_chdir(tmpdir):
                with (
                    mock.patch(
                        self.__module__.replace(
                            "tests.test_cli", "core.synthesize.synthesize_helper"
                        ),
                        side_effect=self.mock_synthesis,
                    ),
                    mute_logger("everyvoice.utils"),
                ):
                    result = self.runner.invoke(
                        app,
                        [
                            "synthesize",
                            str(spec_model_path),
                            "-t",
                            "hello world",
                            "-c",
                            "text.split_text=False",
                            "--output-type",
                            "spec",
                        ],
                    )
                    assert result.exit_code == 0
                    assert "split_text=False" in result.stdout


class MockModelForPrepare:
    class Dummy:
        pass

    def __init__(
        self,
        lang2id={"foo": 1},
        speaker2id={"bar": 2},
        filelist_loader=generic_psv_filelist_reader,
        multilingual=True,
        multispeaker=True,
        target_text_representation_level=TargetTrainingTextRepresentationLevel.characters,
        text_config=TextConfig(boundaries={"foo": {"strong": ".!?", "weak": ",;:"}}),
    ):
        self.lang2id = lang2id
        self.speaker2id = speaker2id
        self.config = self.Dummy()
        self.config.text = text_config
        self.config.training = self.Dummy()
        self.config.training.filelist_loader = filelist_loader
        self.config.model = self.Dummy()
        self.config.model.multilingual = multilingual
        self.config.model.multispeaker = multispeaker
        self.config.model.target_text_representation_level = (
            target_text_representation_level
        )


# TODO: Currently, an extra unwanted split occurs on the period in "Mr. Neild".
# In future versions, we would like to prevent erroneous splitting on abbreviations.
class TestPrepareSynthesizeData:
    """"""

    def test_filelist_language(self):
        """
        Use a different language than the one provided in the filelist.
        """
        data = prepare_synthesize_data(
            texts=[],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=Path(__file__).parent / "data/filelist.psv",
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
        )
        assert len(data) == 11
        assert all((d["language"] == "foo" for d in data))

    def test_filelist_speaker(self):
        """
        Use a different speaker than the one provided in the filelist.
        """
        data = prepare_synthesize_data(
            texts=[],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=Path(__file__).parent / "data/filelist.psv",
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
        )
        assert (
            data[-1]["basename"] == "LJ002 this is a really long basename"
        ), "Asserts that if a filelist provides a basename, it won't get slugified or truncated"
        assert len(data) == 11
        assert all((d["speaker"] == "bar" for d in data))

    def test_plain_filelist(self):
        data = prepare_synthesize_data(
            texts=[],
            language=None,
            speaker=None,
            duration_control=1.0,
            filelist=Path(__file__).parent / "data/filelist.txt",
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
        )
        assert (
            data[-1]["basename"] == "Neild-found-a-man-na-80dfa7e5"
        ), "Asserts that basenames are truncated and slugified"
        assert len(data) == 10
        assert all((d["language"] == "foo" for d in data))
        assert all((d["speaker"] == "bar" for d in data))

    def test_chunking(self):
        """
        Provide a long text and verify that it is being chunked properly.
        """

        a = "There are approximately 70 Indigenous languages spoken in Canada from 10 distinct language families."
        b = "As a consequence of the residential school system and other policies of cultural suppression, the majority of these languages now have fewer than 500 fluent speakers remaining, most of them elderly."

        data = prepare_synthesize_data(
            texts=[a + " " + b],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=None,
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
        )
        assert len(data) == 2
        assert data[0]["characters"] == a
        assert data[1]["characters"] == b
        assert not data[0]["is_last_input_chunk"]
        assert data[1]["is_last_input_chunk"]

    def test_no_chunking(self):
        """
        Provide a long text and verify that it is not chunked when split_text = False.
        """

        a = "There are approximately 70 Indigenous languages spoken in Canada from 10 distinct language families."
        b = "As a consequence of the residential school system and other policies of cultural suppression, the majority of these languages now have fewer than 500 fluent speakers remaining, most of them elderly."

        data = prepare_synthesize_data(
            texts=[a + " " + b],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=None,
            model=MockModelForPrepare(
                text_config=TextConfig(
                    split_text=False,
                    boundaries={"foo": {"strong": ".!?", "weak": ",;:"}},
                ),
            ),
            text_representation=DatasetTextRepresentation.characters,
        )
        assert len(data) == 1
        assert data[0]["characters"] == a + " " + b
        assert data[0]["is_last_input_chunk"]

    @pytest.mark.parametrize("split_text", [True, False])
    @pytest.mark.parametrize("source", ["texts", "psv", "plain"])
    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_texts_are_skipped(self, split_text, source, blank, tmp_path):
        """Blank texts are skipped and logged, whether texts are split or not"""
        texts = ["hello there", blank, "bye now"]
        filelist = None
        where = "text 1"
        if source == "psv":
            filelist = tmp_path / "filelist.psv"
            filelist.write_text(
                "basename|characters|language|speaker\n"
                + "".join(f"utt{i}|{text}|foo|bar\n" for i, text in enumerate(texts)),
                encoding="utf8",
            )
            where = f"text 1 of {filelist}"
        elif source == "plain":
            filelist = tmp_path / "filelist.txt"
            filelist.write_text("".join(t + "\n" for t in texts), encoding="utf8")
            where = f"text 1 of {filelist} (line 2)"
        with mock.patch.object(core_synthesize, "logger") as mock_logger:
            data = prepare_synthesize_data(
                texts=None if filelist else texts,
                language="foo",
                speaker="bar",
                duration_control=1.0,
                filelist=filelist,
                model=MockModelForPrepare(),
                text_representation=DatasetTextRepresentation.characters,
                split_text=split_text,
            )
        assert [(d["index"], d["characters"]) for d in data] == [
            (0, "hello there"),
            (2, "bye now"),
        ]
        assert all(d["is_last_input_chunk"] for d in data)
        mock_logger.info.assert_any_call(f"Skipping {where}: it is empty or blank.")

    @pytest.mark.parametrize("split_text", [True, False])
    def test_punctuation_only_texts_are_kept(self, split_text):
        """chunk_text() leaves out chunks of only punctuation, but a text of only
        punctuation is still synthesized, as when it isn't split"""
        data = prepare_synthesize_data(
            texts=["hello there", " ... ", "bye now. ..... Again"],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=None,
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
            split_text=split_text,
            desired_length=5,
            max_length=50,
        )
        texts = [(d["index"], d["characters"]) for d in data]
        if split_text:
            # Within a longer text, the "....." chunk is still left out
            assert texts == [
                (0, "hello there"),
                (1, "..."),
                (2, "bye now."),
                (2, "Again"),
            ]
        else:
            assert texts == [
                (0, "hello there"),
                (1, " ... "),
                (2, "bye now. ..... Again"),
            ]

    @pytest.mark.parametrize("source", ["texts", "psv", "plain"])
    def test_space_after(self, source, tmp_path):
        """Chunks cut in the middle of a word have no space after them"""
        text = "abcdefghij klmnopqrst uvwxyz"
        filelist = None
        if source == "psv":
            filelist = tmp_path / "filelist.psv"
            filelist.write_text(
                f"basename|characters|language|speaker\nutt0|{text}|foo|bar\n",
                encoding="utf8",
            )
        elif source == "plain":
            filelist = tmp_path / "filelist.txt"
            filelist.write_text(text + "\n", encoding="utf8")
        data = prepare_synthesize_data(
            texts=None if filelist else [text],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=filelist,
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
            split_text=True,
            desired_length=5,
            max_length=10,
        )
        assert [(d["characters"], d["space_after"]) for d in data] == [
            ("abcdefghij", True),  # cut just before a space
            ("klmnopqrs", False),  # cut in the middle of a word
            ("t uvwxyz", False),  # last chunk
        ]

    def test_long_punctuation_only_text_is_chunked(self):
        """Even when chunk_text() leaves it nothing, a long text is chunked,
        to bound the memory synthesis needs"""
        text = "." * 10_000
        data = prepare_synthesize_data(
            texts=[text],
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=None,
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
            split_text=True,
            desired_length=100,
            max_length=200,
        )
        chunks = [d["characters"] for d in data]
        assert len(chunks) == 50
        assert all(len(chunk) == 200 for chunk in chunks)
        assert "".join(chunks) == text
        assert [d["chunk_index"] for d in data] == list(range(50))
        assert [d["is_last_input_chunk"] for d in data] == [False] * 49 + [True]
        # Contiguous slices of the text: no space between them
        assert not any(d["space_after"] for d in data)

    def test_all_blank_psv_filelist(self, tmp_path):
        """A PSV filelist whose rows are all blank is not read as plain text,
        which would synthesize its header line"""
        filelist = tmp_path / "filelist.psv"
        filelist.write_text(
            "basename|characters|language|speaker\nutt0||foo|bar\n", encoding="utf8"
        )
        data = prepare_synthesize_data(
            texts=None,
            language="foo",
            speaker="bar",
            duration_control=1.0,
            filelist=filelist,
            model=MockModelForPrepare(),
            text_representation=DatasetTextRepresentation.characters,
        )
        assert data == []

    def test_get_text_split_params(self):
        """
        Tests the helper function get_text_split_params()
        """

        contact_info = ContactInformation(
            contact_name="Test Runner", contact_email="info@everyvoice.ca"
        )

        text_config = TextConfig(
            boundaries={
                "eng": {"strong": "‽", "weak": ":?"},
                "default": {"strong": "!?", "weak": ",;"},
            }
        )

        stats = Stats(
            pitch=StatsInfo(
                min=150, max=300, std=2.0, mean=0.5, norm_max=1.0, norm_min=0.1
            ),
            energy=StatsInfo(
                min=0.1, max=10.0, std=2.0, mean=0.5, norm_max=1.0, norm_min=0.1
            ),
            character_length=StatsInfo(
                min=1, max=2, std=3, mean=4, norm_max=5, norm_min=6
            ),
            phone_length=StatsInfo(min=6, max=5, std=4, mean=3, norm_max=2, norm_min=1),
        )

        fs2_config = FastSpeech2Config(contact=contact_info, text=text_config)

        model = FastSpeech2(
            config=fs2_config,
            lang2id={"default": 0},
            speaker2id={"default": 0},
            stats=stats,
        )

        split_text, split_params = get_text_split_params(
            model, language="eng", text_representation="phones"
        )
        desired_length, max_length, strong_boundaries, weak_boundaries = split_params

        assert split_text
        assert desired_length == 3
        assert max_length == 5
        assert strong_boundaries == "‽"
        assert weak_boundaries == ":?"

        # Missing length stats for the requested representation: use the defaults
        model.stats = stats.model_copy(update={"character_length": None})
        split_text, split_params = get_text_split_params(
            model, language="eng", text_representation="characters"
        )
        assert split_text
        assert split_params[:2] == (100, 200)

        # No stats at all: use the defaults too
        model.stats = None
        split_text, split_params = get_text_split_params(
            model, language="eng", text_representation="phones"
        )
        assert split_text
        assert split_params[:2] == (100, 200)

        # Lengths given by the caller override the stats
        model.stats = stats
        split_text, split_params = get_text_split_params(
            model,
            language="eng",
            text_representation="phones",
            desired_length=7,
            max_length=9,
        )
        assert split_text
        assert split_params == (7, 9, "‽", ":?")

        # split_text given by the caller overrides the config, both ways
        split_text, _ = get_text_split_params(
            model, language="eng", text_representation="phones", split_text=False
        )
        assert not split_text
        model.config.text.split_text = False
        split_text, split_params = get_text_split_params(
            model, language="eng", text_representation="phones"
        )
        assert not split_text
        split_text, split_params = get_text_split_params(
            model, language="eng", text_representation="phones", split_text=True
        )
        assert split_text
        assert split_params == (3, 5, "‽", ":?")


class TestValidateDataWithModel:
    """
    Validate different combination of user provided options against model configuration.
    """

    def test_multilingual_invalid_language(self):
        """
        The model is multilingual and the user provided a language that is not supported by the model.
        """
        language = "UNSUPPORTED"
        config = FastSpeech2Config(contact=CONTACT)
        config.model.multilingual = True
        model_languages = {"L1", "L2"}
        with pytest.raises(
            ValueError,
            match=f"You provided {set((language,))} which is not a language supported by the model {model_languages}.",
        ):
            validate_data_keys_with_model_keys(
                data_keys={language},
                model_keys=model_languages,
                key="language",
                multi=bool(model_languages),
            )
        language_two = "ALSO_UNSUPPORTED"
        with pytest.raises(
            ValueError,
            match=f"You provided {set((language, language_two))} which are not languages that are supported by the model {model_languages}.",
        ):
            validate_data_keys_with_model_keys(
                data_keys={language, language_two},
                model_keys=model_languages,
                key="language",
                multi=bool(model_languages),
            )

    def test_not_multilingual_with_language(self):
        """
        The model is not multilingual and the user provided a language.
        """
        language = "L3"
        config = FastSpeech2Config(contact=CONTACT)
        config.model.multilingual = False
        model_languages = set()
        with pytest.raises(
            ValueError, match="The current model doesn't support multiple languages"
        ):
            validate_data_keys_with_model_keys(
                data_keys={language},
                model_keys=model_languages,
                key="language",
                multi=bool(model_languages),
            )

    def test_multispeaker_invalid_speaker(self):
        """
        The model is multispeaker and the user provided a speaker that is not supported by the model.
        """
        speaker = "UNSUPPORTED"
        config = FastSpeech2Config(contact=CONTACT)
        config.model.multispeaker = True
        model_speakers = {"S1", "S2"}
        with pytest.raises(
            ValueError,
            match=f"You provided {set((speaker,))} which is not a speaker supported by the model {model_speakers}.",
        ):
            validate_data_keys_with_model_keys(
                data_keys={speaker},
                model_keys=model_speakers,
                key="speaker",
                multi=bool(model_speakers),
            )

    def test_not_multispeaker_with_speaker(self):
        """
        The model is not multispeaker and the user provided a speaker.
        """
        speaker = "s3"
        config = FastSpeech2Config(contact=CONTACT)
        config.model.multispeaker = False
        model_speakers = set()
        with pytest.raises(
            ValueError, match="The current model doesn't support multiple speakers"
        ):
            validate_data_keys_with_model_keys(
                data_keys={speaker},
                model_keys=model_speakers,
                key="speaker",
                multi=bool(model_speakers),
            )


class TestCheckData(PreprocessedAudioFixture):
    def test_check_data(self):
        filelist = generic_psv_filelist_reader(TEST_DATA_DIR / "metadata.psv")
        checked_data = check_data_from_filelist(
            self.preprocessor, filelist, heavy_objective_evaluation=True
        )
        assert "pesq" in checked_data[0]
        assert "stoi" in checked_data[0]
        assert "si_sdr" in checked_data[0]
        assert checked_data[0]["pesq"] > 3.0
        assert checked_data[0]["pesq"] < 5.0
        assert checked_data[0]["duration"] == pytest.approx(5.17, abs=0.01)


def test_removed_style_reference_option():
    """--style-reference is hidden, and explains that it was removed."""
    check_data_app = typer.Typer()
    check_data_app.command()(check_data_command)
    runner = CliRunner()
    with TemporaryDirectory() as tmpdir:
        file = Path(tmpdir) / "file"
        file.touch()
        for cli, args in (
            (app, ["synthesize", str(file), "--text", "hello"]),
            (check_data_app, [str(file), str(file)]),
        ):
            assert (
                "--style-reference" not in runner.invoke(cli, args + ["--help"]).output
            )
            result = runner.invoke(cli, args + ["--style-reference", str(file)])
            assert result.exit_code != 0
            assert "--style-reference was removed in EveryVoice 0.6.0" in flatten_log(
                result.output
            )


class TestCLI:
    """
    Validate that all subcommands are accessible.
    """

    subcommands = ("benchmark", "preprocess", "synthesize", "train")

    def setup_method(self):
        self.runner = CliRunner()

    def test_commands_present(self, subtests):
        """
        Each subcommand is present in the the command's help message.
        """
        result = self.runner.invoke(app, ["--help"])
        for command in self.subcommands:
            with subtests.test(msg=command):
                assert command in result.stdout

    def test_command_help_messages(self, subtests):
        """
        Each subcommand has its help message.
        """
        for subcommand in self.subcommands:
            with subtests.test(msg=subcommand):
                result = self.runner.invoke(app, [subcommand, "--help"])
                assert result.exit_code == 0
                result = self.runner.invoke(app, [subcommand, "-h"])
                assert result.exit_code == 0
