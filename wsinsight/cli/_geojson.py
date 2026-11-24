from __future__ import annotations

from collections.abc import Iterable

import click

from ..geojson import normalized_geojson_class_name


def normalized_geojson_class_names(
    values: Iterable[object], *, property_name: str
) -> list[str]:
    class_names = set()
    for index, value in enumerate(values):
        try:
            class_names.add(
                normalized_geojson_class_name(
                    value, feature_index=index, property_name=property_name
                )
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    return sorted(class_names)
