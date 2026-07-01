from __future__ import annotations

from pathlib import Path


def inspect_grabmyo_root(data_root: str | Path) -> str:
    """Return a lightweight local-directory summary.

    The real GRABMyo loader is intentionally separate from the synthetic
    backend. V1 does not guess a file schema or download data automatically.
    """

    root = Path(data_root)
    if not root.exists():
        return (
            f"GRABMyo root does not exist: {root}\n"
            "Create/download the dataset outside git, then point the CLI at it."
        )

    files = [path for path in root.rglob("*") if path.is_file()]
    suffix_counts: dict[str, int] = {}
    for path in files:
        suffix_counts[path.suffix.lower() or "<none>"] = (
            suffix_counts.get(path.suffix.lower() or "<none>", 0) + 1
        )
    lines = [
        f"GRABMyo candidate root: {root}",
        f"Files found: {len(files)}",
        "File types:",
    ]
    for suffix, count in sorted(suffix_counts.items()):
        lines.append(f"  {suffix}: {count}")
    lines.append("")
    lines.append(
        "V1 can inspect this directory but does not yet parse raw GRABMyo files. "
        "Add a supported manifest/loader before treating results as a real GRABMyo benchmark."
    )
    return "\n".join(lines)

