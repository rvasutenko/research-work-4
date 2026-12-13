"""Тесты CLI."""

from typer.testing import CliRunner

from nir import __version__
from nir.cli.main import app

runner = CliRunner()


def test_version_command():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert f"nir {__version__}" in result.stdout
