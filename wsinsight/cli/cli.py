"""Top-level Click group wiring wsinsight's patch, infer, and run commands."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from typing import Literal

import click
from click.core import ParameterSource

from ..wsi import set_backend
from .agg import agg
from .ecomp import ecomp

# from .convert_csv_to_sbubmi import tosbu
from .export import export
from .hplot import hplot
from .hplot import hplot_finalize_cmd
from .icpp import icpp
from .iedp import iedp
from .infer import infer
from .ncomp import ncomp
from .niche import niche
from .niche import niche_profile_cmd
from .patch import patch
from .reg import reg
from .run import run
from .sptx_import import sptx_import
from .tcomp import tcomp

_logging_levels = ["debug", "info", "warning", "error", "critical"]

# Subcommands hidden unless the user opts into experimental features by
# setting the WSINSIGHT_EXPERIMENTAL environment variable. Keep this list in
# sync with wsinsight.mcp.schema.EXPERIMENTAL_COMMANDS and with
# qupath-extension-wsinsight WSInsightExtension.EXPERIMENTAL_COMMANDS.
# `niche-profile` is gated alongside `niche`: it consumes `niche`'s per-cell
# labels, so it is useless without the experimental niche stage.
_EXPERIMENTAL_COMMANDS = (
    "hplot",
    "hplot-finalize",
    "niche",
    "niche-profile",
    "tcomp",
    "ecomp",
    "agg",
    "import",
    "icpp",
    "iedp",
)


def _experimental_enabled() -> bool:
    v = os.environ.get("WSINSIGHT_EXPERIMENTAL", "").strip().lower()
    return v in {"1", "true", "yes", "on"}


# We use invoke_without_command=True so that 'wsinsight' on its own can be used for
# inference on slides.
@click.group()
@click.option(
    "--backend",
    default=None,
    help="Backend for loading whole slide images.",
    type=click.Choice(["openslide", "tiffslide"]),
)
@click.option(
    "--log-level",
    default="info",
    type=click.Choice(_logging_levels),
    help="Set the logging level. Cellpose defaults to warning unless this is set.",
)
@click.version_option()
@click.pass_context
def cli(
    ctx: click.Context,
    backend: Literal["openslide"] | Literal["tiffslide"] | None,
    log_level: str,
) -> None:
    """Configure logging/backends and expose the core WSInsight subcommands."""

    # Configure logger.
    levels = {level: getattr(logging, level.upper()) for level in _logging_levels}
    level = levels[log_level]
    logging.basicConfig(level=level)
    cellpose_level = (
        logging.WARNING
        if ctx.get_parameter_source("log_level") == ParameterSource.DEFAULT
        else level
    )
    logging.getLogger("cellpose").setLevel(cellpose_level)

    if backend is not None:
        set_backend(backend)

    # Block invocation of experimental subcommands unless opted in. They remain
    # registered so `wsinsight schema` emits a full schema for the QuPath
    # extension, but cannot be executed without WSINSIGHT_EXPERIMENTAL=1.
    sub = ctx.invoked_subcommand
    if sub in _EXPERIMENTAL_COMMANDS and not _experimental_enabled():
        raise click.UsageError(
            f"'{sub}' is an experimental WSInsight subcommand. "
            "Set WSINSIGHT_EXPERIMENTAL=1 to enable it."
        )


cli.add_command(run)
cli.add_command(patch)
cli.add_command(infer)
# cli.add_command(tosbu)
cli.add_command(export)
cli.add_command(hplot)
cli.add_command(hplot_finalize_cmd)
cli.add_command(icpp)
cli.add_command(iedp)
cli.add_command(reg)
cli.add_command(ncomp)
cli.add_command(ecomp)
cli.add_command(tcomp)
cli.add_command(niche)
cli.add_command(niche_profile_cmd)
cli.add_command(agg)
cli.add_command(sptx_import)

# Hide experimental commands from --help unless WSINSIGHT_EXPERIMENTAL is set.
# They remain registered so `schema` can emit the full schema; invocation is
# blocked in the group callback above.
if not _experimental_enabled():
    for _name in _EXPERIMENTAL_COMMANDS:
        _cmd = cli.commands.get(_name)
        if _cmd is not None:
            _cmd.hidden = True


def _describe_param(param: click.Parameter) -> dict[str, Any]:
    """Serialise one Click option/argument into a JSON-friendly dict."""
    kind: str
    choices: list[str] = []
    t = param.type
    if isinstance(t, click.Choice):
        kind = "choice"
        choices = list(t.choices)
    elif isinstance(t, click.Path):
        kind = "path"
    elif isinstance(t, click.types.BoolParamType):
        kind = "bool"
    elif isinstance(t, click.types.IntParamType):
        kind = "int"
    elif isinstance(t, click.types.FloatParamType):
        kind = "float"
    else:
        kind = "string"

    default = param.default
    if callable(default):
        default = None
    if isinstance(default, Path):
        default = str(default)
    # Make sure the default is JSON-serialisable; Click sometimes uses sentinel
    # objects (e.g. UNSET) to mark "no default" for required options.
    try:
        json.dumps(default)
    except TypeError:
        default = None

    entry: dict[str, Any] = {
        "name": param.name,
        "kind": kind,
        "required": bool(param.required),
        "default": default,
        "help": (param.help if isinstance(param, click.Option) else "") or "",
        "multiple": bool(getattr(param, "multiple", False)),
        # >1 for click tuple types, e.g. type=(int, int): the value must reach
        # the CLI as that many separate tokens, not one bracketed string.
        "nargs": int(getattr(param, "nargs", 1) or 1),
        "is_flag": bool(getattr(param, "is_flag", False)),
    }
    if isinstance(param, click.Option):
        entry["param_type"] = "option"
        # First declaration is typically the long option (e.g. "--wsi-dir")
        entry["flags"] = list(param.opts) + list(param.secondary_opts)
    else:
        entry["param_type"] = "argument"
        entry["flags"] = []
    if choices:
        entry["choices"] = choices
    if kind == "path":
        entry["path_file_okay"] = bool(getattr(t, "file_okay", True))
        entry["path_dir_okay"] = bool(getattr(t, "dir_okay", True))
        entry["path_exists"] = bool(getattr(t, "exists", False))
    return entry


def _describe_command(name: str, cmd: click.Command) -> dict[str, Any]:
    ctx = click.Context(cmd, info_name=name)
    params: list[dict[str, Any]] = []
    for p in cmd.get_params(ctx):
        # Skip auto-added --help
        if p.name == "help":
            continue
        params.append(_describe_param(p))
    return {
        "name": name,
        "help": (cmd.help or cmd.short_help or "").strip(),
        "params": params,
    }


def _package_version() -> str:
    """Version of the installed wsinsight, so consumers can spot schema/image skew."""
    try:
        from importlib.metadata import version

        return version("wsinsight")
    except Exception:
        return "unknown"


@cli.command(name="schema")
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="Write the schema JSON to this file instead of stdout.",
)
@click.option(
    "--models-only",
    is_flag=True,
    default=False,
    help="Emit only the model zoo: the active registry path and its entries, "
    "omitting the (much larger) command surface.",
)
@click.option(
    "--commands-only",
    is_flag=True,
    default=False,
    help="Emit only the names of the registered subcommands as a flat JSON "
    'object: {"commands": [...]}. Cheaper than the full schema for callers '
    "that only need to know what subcommands exist (e.g. wsinsight.sh).",
)
def schema_cmd(output_path: str | None, models_only: bool, commands_only: bool) -> None:
    """Emit a machine-readable JSON schema of every wsinsight subcommand.

    Intended for downstream tools (e.g. the QuPath extension) that want to
    auto-generate forms without hard-coding the CLI surface. The output is a
    JSON object with a ``commands`` dict keyed by subcommand name, plus a
    ``models`` list describing the zoo entries this installation can resolve.

    With ``--models-only`` the ``commands`` block is omitted and the registry
    actually in use is reported, which answers "which zoo am I resolving
    against?" without the caller parsing a ~130 kB document.

    With ``--commands-only`` only the names of registered subcommands are
    emitted (omitting the per-command descriptor and model zoo). This is
    useful for callers — e.g. the ``wsinsight.sh`` wrapper — that need to
    decide whether a positional argument is a wsinsight subcommand without
    parsing the full ~130 kB document.
    """
    from ..modellib.models import list_registered_models
    from ..modellib.models import resolve_zoo_registry_path

    if commands_only:
        schema: dict[str, Any] = {
            "schema_version": 1,
            "wsinsight_version": _package_version(),
            "commands": sorted(
                name for name in cli.commands.keys() if name != "schema"
            ),
        }
        payload = json.dumps(schema, indent=2, sort_keys=True)
        if output_path:
            Path(output_path).write_text(payload + "\n", encoding="utf-8")
        else:
            click.echo(payload)
        return

    schema = {
        "schema_version": 1,
        "wsinsight_version": _package_version(),
        "models": list_registered_models(),
    }
    if models_only:
        registry = resolve_zoo_registry_path()
        schema["registry_path"] = str(registry) if registry else None
        # The lookup may land on a symlink; weights are resolved beside the target.
        schema["registry_resolved"] = (
            str(Path(registry).resolve()) if registry else None
        )
    else:
        schema["commands"] = {}
        for name, cmd in cli.commands.items():
            if name == "schema":
                continue
            schema["commands"][name] = _describe_command(name, cmd)
    payload = json.dumps(schema, indent=2, sort_keys=True)
    if output_path:
        Path(output_path).write_text(payload + "\n", encoding="utf-8")
    else:
        click.echo(payload)
