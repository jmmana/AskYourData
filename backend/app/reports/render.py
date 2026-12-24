"""El correo de un informe: HTML con estilos en línea, que es lo que admiten los clientes de correo,
y una versión en texto."""

from html import escape
from typing import Any

from app.agent.answer import DEFAULT_LOCALE, format_value
from app.reports.panels import PanelResult

MAX_ROWS = 20  # por panel: el resto se ve en la app

_CELL = "padding:6px 10px;border-bottom:1px solid #e2e8f0;"
_MUTED = "color:#64748b;font-size:13px;"
WHY = "Recibes este correo porque programaste este tablero. Puedes cambiarlo o quitarlo desde ahí."


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _cell(value: Any, locale: str) -> str:
    if value is None:
        return "—"
    return format_value(value, locale=locale) if _is_number(value) else str(value)


def _is_table(panel: PanelResult) -> bool:
    """Una sola cifra ya la dice la respuesta."""
    return len(panel.rows) > 1 or (len(panel.rows) == 1 and len(panel.columns) > 1)


def _subtitle(panel: PanelResult) -> str:
    """El período. Si el rol no puede ver el SQL no llega aparte: lo dice la respuesta."""
    return panel.period or (panel.answer if _is_table(panel) else "")


def _more(panel: PanelResult) -> str | None:
    if panel.row_count <= MAX_ROWS:
        return None
    return f"Se muestran {MAX_ROWS} filas de {format_value(panel.row_count)}."


def render_text(name: str, panels: list[PanelResult], link: str) -> str:
    parts = [name]
    for panel in panels:
        lines = [panel.name + (f" ({subtitle})" if (subtitle := _subtitle(panel)) else "")]
        if panel.problem is not None:
            lines.append(panel.problem)
        elif _is_table(panel):
            locale = panel.locale or DEFAULT_LOCALE
            lines.append(" | ".join(panel.columns))
            lines += [" | ".join(_cell(v, locale) for v in row) for row in panel.rows[:MAX_ROWS]]
            lines += [more] if (more := _more(panel)) else []
        else:
            lines.append(panel.answer)
        parts.append("\n".join(lines))
    return "\n\n".join([*parts, f"Ver el tablero: {link}", WHY]) + "\n"


def render_html(name: str, panels: list[PanelResult], link: str) -> str:
    """Todo texto pasa por `escape`: los nombres y los datos pueden traer HTML de otra persona."""
    body = "".join(_panel(panel) for panel in panels)
    return (
        '<!doctype html><html lang="es"><body style="margin:0;background:#f8fafc;padding:24px 12px;'
        'font-family:Arial,Helvetica,sans-serif;color:#0f172a;">'
        '<div style="max-width:680px;margin:0 auto;">'
        f'<h1 style="font-size:22px;margin:0 0 16px;">{escape(name)}</h1>{body}'
        f'<p style="margin:20px 0;"><a href="{escape(link)}" style="background:#4f46e5;color:#fff;'
        'padding:10px 16px;border-radius:6px;text-decoration:none;">Ver el tablero</a></p>'
        f'<p style="{_MUTED}">{escape(WHY)}</p></div></body></html>'
    )


def _panel(panel: PanelResult) -> str:
    period = f'<p style="{_MUTED}margin:0 0 10px;">{escape(_subtitle(panel))}</p>'
    if panel.problem is not None:
        content = f'<p style="margin:0;color:#b91c1c;">{escape(panel.problem)}</p>'
    elif _is_table(panel):
        content = _table(panel)
    else:
        content = f'<p style="margin:0;font-size:16px;">{escape(panel.answer)}</p>'
    return (
        '<div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px;'
        'margin:0 0 16px;overflow-x:auto;">'
        f'<h2 style="font-size:16px;margin:0 0 4px;">{escape(panel.name)}</h2>'
        f"{period if _subtitle(panel) else ''}{content}</div>"
    )


def _table(panel: PanelResult) -> str:
    locale = panel.locale or DEFAULT_LOCALE
    shown = panel.rows[:MAX_ROWS]
    right = [any(_is_number(row[i]) for row in shown) for i in range(len(panel.columns))]
    align = ["right" if number else "left" for number in right]
    head = "".join(
        f'<th style="{_CELL}text-align:{side};background:#f1f5f9;">{escape(column)}</th>'
        for column, side in zip(panel.columns, align, strict=True)
    )
    rows = "".join(
        "<tr>"
        + "".join(
            f'<td style="{_CELL}text-align:{side};">{escape(_cell(value, locale))}</td>'
            for value, side in zip(row, align, strict=True)
        )
        + "</tr>"
        for row in shown
    )
    more = _more(panel)
    note = f'<p style="{_MUTED}margin:8px 0 0;">{escape(more)}</p>' if more else ""
    return (
        '<table style="border-collapse:collapse;width:100%;font-size:14px;">'
        f"<tr>{head}</tr>{rows}</table>{note}"
    )
