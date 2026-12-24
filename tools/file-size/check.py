"""Archivos pequeños: ningún archivo de código nuevo pasa de 300 líneas.

    python tools/file-size/check.py                    # falla si algo se pasa o creció
    python tools/file-size/check.py --update-baseline  # baja o quita entradas; nunca sube ni agrega

Los que ya se pasaban están en `baseline.json` con su tamaño y solo pueden encoger. Lo corre
`backend/tests/test_file_size.py` en cada PR.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LIMIT = 300
ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = Path(__file__).with_name("baseline.json")
EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".mjs"}
SKIPPED = (".d.ts", "_generated.py")
# Un archivo que declara en sus primeras líneas que es generado no se mide.
GENERATED = re.compile(
    r"@generated|auto-?generated|generated (by|from)|generado (por|desde|con)|do not edit",
    re.IGNORECASE,
)


def is_generated(text: str) -> bool:
    return GENERATED.search("\n".join(text.splitlines()[:5])) is not None


def measure(root: Path = ROOT) -> dict[str, int]:
    """Líneas de cada archivo de código del repositorio, incluidos los nuevos sin confirmar."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    sizes = {}
    for name in sorted(filter(None, listed.split("\0"))):
        path = root / name
        if path.suffix not in EXTENSIONS or name.endswith(SKIPPED) or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if not is_generated(text):
            sizes[name] = len(text.splitlines())
    return sizes


def compare(sizes: dict[str, int], baseline: dict[str, int]) -> list[str]:
    """Qué incumple la regla: archivos nuevos sobre el límite y conocidos que crecieron."""
    problems = []
    for name, lines in sizes.items():
        if lines <= LIMIT:
            continue
        if name not in baseline:
            problems.append(f"{name}: {lines} líneas, el límite es {LIMIT}")
        elif lines > baseline[name]:
            problems.append(f"{name}: creció de {baseline[name]} a {lines} líneas")
    return problems


def shrink(sizes: dict[str, int], baseline: dict[str, int]) -> dict[str, int]:
    """Línea base al día: baja o quita entradas, nunca sube ni agrega."""
    return {
        name: min(known, sizes[name])
        for name, known in baseline.items()
        if sizes.get(name, 0) > LIMIT
    }


def load_baseline() -> dict[str, int]:
    baseline: dict[str, int] = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return baseline


def main() -> int:
    parser = argparse.ArgumentParser(description="Comprueba el tamaño de los archivos de código")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    sizes = measure()
    if args.update_baseline:
        smaller = shrink(sizes, load_baseline())
        BASELINE_PATH.write_text(json.dumps(smaller, indent=2) + "\n", encoding="utf-8")
        print(f"Quedan {len(smaller)} archivos por dividir")
        return 0
    problems = compare(sizes, load_baseline())
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(
            "Divide por propósito en archivos con nombre de lo que hacen, nunca numerados "
            "(CONTRIBUTING.md#archivos-pequeños).",
            file=sys.stderr,
        )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
