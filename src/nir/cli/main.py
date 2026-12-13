"""Консольный интерфейс `nir`."""

import typer

from nir import __version__
from nir.cli.data import data_app
from nir.cli.kaggle import kaggle_app
from nir.cli.label import label_app
from nir.cli.ocr import ocr_app
from nir.cli.vk import vk_app

app = typer.Typer(
    name="nir",
    help="Система выявления и классификации визуального деструктивного контента во «ВКонтакте».",
    no_args_is_help=True,
)

app.add_typer(data_app, name="data")
app.add_typer(kaggle_app, name="kaggle")
app.add_typer(label_app, name="label")
app.add_typer(ocr_app, name="ocr")
app.add_typer(vk_app, name="vk")


@app.callback()
def callback() -> None:
    """Корневая команда `nir`. Без подкоманды выводит справку."""


@app.command()
def version() -> None:
    """Показать версию системы."""
    typer.echo(f"nir {__version__}")


def main() -> None:
    """Точка входа CLI."""
    app()


if __name__ == "__main__":
    main()
