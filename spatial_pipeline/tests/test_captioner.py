import pytest

from spatial_pipeline.config import CaptionerConfig
from spatial_pipeline.contracts import Frame
from spatial_pipeline.modules.captioner import _load_prompt, _parse_phrases, discover_objects


def test_named_prompt_loads_outside_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    prompt = _load_prompt("object_appearance_v1")

    assert prompt.startswith("Identify distinct visible physical objects in this image")
    assert "Return only one flat JSON array of strings" in prompt


def test_missing_prompt_fails_before_model_loading(tmp_path):
    config = CaptionerConfig("qwen2_5_vl", None, "cpu", "missing_prompt", 1024)

    with pytest.raises(FileNotFoundError, match="missing_prompt.txt"):
        discover_objects([Frame(0, 0.0, tmp_path / "rgb.png")], config)


@pytest.mark.parametrize("name", ["../object_appearance_v1", "sub/prompt", "object_appearance_v1.txt"])
def test_prompt_reference_is_a_name(name):
    with pytest.raises(ValueError, match="captioner.prompt_name"):
        _load_prompt(name)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('["red chair", "blue lamp"]', ["red chair", "blue lamp"]),
        ('```json\n["red chair"]\n```', ["red chair"]),
        ('```JSON\n[]\n```', []),
        ('```\n["red chair"]\n```', ["red chair"]),
        (
            '```json\n["person wearing black shirt", "Toshiba sign", '
            '"people walking"]\n```',
            ["person wearing black shirt", "Toshiba sign", "people walking"],
        ),
    ],
)
def test_parse_phrases_accepts_a_whole_json_array(response, expected):
    assert _parse_phrases(response, frame_id=3) == expected


@pytest.mark.parametrize(
    "response",
    [
        'Answer: ["red chair"]',
        '["red chair"]\nDone.',
        '```json\n["red chair"]\n```\n```json\n["blue lamp"]\n```',
        '```json\n["red chair"]',
        '["red chair"',
        '[["red chair"]]',
        '{"objects": ["red chair"]}',
        '[1]',
        '[""]',
    ],
)
def test_parse_phrases_rejects_anything_except_one_flat_array(response):
    with pytest.raises(ValueError):
        _parse_phrases(response, frame_id=3)


def test_parse_phrases_trims_and_removes_only_exact_duplicates():
    assert _parse_phrases(
        '[" red chair ", "red chair", "Red chair"]', frame_id=3
    ) == ["red chair", "Red chair"]
