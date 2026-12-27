"""python -m plato_torch CLI: list / schema / demo."""
import json

from plato_torch.__main__ import main


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "25 presets" in out
    for name in ("deadband", "fractal", "refraction", "wiki",
                 "reinforce"):
        assert name in out


def test_cli_schema(capsys):
    assert main(["schema", "deadband"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["preset"] == "deadband"
    assert "points" in json.dumps(schema["feed"])


def test_cli_demo(capsys):
    assert main(["demo", "wiki"]) == 0
    out = capsys.readouterr().out
    assert "feed 5/5" in out
    assert "sentiment:" in out
    assert "sentiment_history:" in out
