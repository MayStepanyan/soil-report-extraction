import pytest

from soil_report_extraction import __version__
from soil_report_extraction.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_arguments_is_ok() -> None:
    assert main([]) == 0
