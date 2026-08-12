from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from deadlineai.cli import build_parser

REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("program", ["guardian-angel", "deadlineai"])
def test_public_and_compatibility_cli_help(
    program: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        build_parser(prog=program).parse_args(["--help"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert help_text.startswith(f"usage: {program}")
    assert "Guardian Angel" in help_text
    assert "Millisecond pedestrian awareness for EVs" in help_text


def test_console_scripts_share_one_stable_implementation() -> None:
    configuration = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = configuration["project"]["scripts"]

    assert scripts["guardian-angel"] == "deadlineai.cli:main"
    assert scripts["deadlineai"] == "deadlineai.cli:main"
    assert configuration["project"]["name"] == "deadlineai"


def test_guardian_cli_defaults_to_public_evidence_layer() -> None:
    public = build_parser(prog="guardian-angel").parse_args(["evidence", "verify", "--quick"])
    compatibility = build_parser(prog="deadlineai").parse_args(["evidence", "verify", "--quick"])

    assert public.evidence_root == Path("guardian-angel-evidence")
    assert compatibility.evidence_root == Path("evidence")


def test_primary_public_document_links_resolve() -> None:
    expected = (
        REPOSITORY / "guardian-angel-evidence/README.md",
        REPOSITORY / "guardian-angel-evidence/TECHNICAL_ATTESTATION.md",
        REPOSITORY / "guardian-angel-evidence/site/index.html",
        REPOSITORY / "reports/ARM_CROSS_PLATFORM_VALIDATION.md",
        REPOSITORY / "submission/DEVPOST_DRAFT.md",
    )

    assert all(path.is_file() for path in expected)
