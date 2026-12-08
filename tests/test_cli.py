"""Tests for CLI prediction and argument parsing."""

from airbnb_pricing.cli import build_parser, main


def test_cli_predict_with_trained_model(capsys):
    main(
        [
            "predict",
            "--accommodates",
            "4",
            "--bedrooms",
            "2",
            "--bathrooms",
            "1.5",
            "--room-type",
            "Entire home/apt",
            "--neighbourhood",
            "Mission",
        ]
    )
    out = capsys.readouterr().out
    assert "Predicted nightly price: $" in out


def test_cli_parser_commands():
    parser = build_parser()
    args = parser.parse_args(["train"])
    assert args.command == "train"
