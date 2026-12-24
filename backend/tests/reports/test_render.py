"""El correo de un informe."""

from app.reports.panels import PanelResult
from app.reports.render import render_html, render_text

LINK = "https://datos.example.com/tableros?tablero=1"


def test_escapa_lo_que_viene_de_la_base_y_recorta_las_filas() -> None:
    rows = [["<img src=x onerror=alert(1)>", 1234567.5], *([["b", None]] * 24)]
    table = PanelResult("Ventas <b>", "Este mes", "", ["cliente", "total"], rows, 25, "es-CO")
    one = PanelResult("Total", None, "Ventas netas: $10.", ["valor"], [[10]], 1)
    broken = PanelResult("Rota", problem="La métrica ya no existe")
    panels = [table, one, broken]

    html = render_html("Mi <tablero>", panels, LINK)
    assert "<img" not in html and "&lt;img src=x" in html
    assert "Mi &lt;tablero&gt;" in html and "Ventas &lt;b&gt;" in html
    assert "1.234.567,50" in html and "—" in html
    assert "Se muestran 20 filas de 25." in html
    assert html.count("<tr>") == 21  # la cabecera y 20 filas
    assert "La métrica ya no existe" in html and f'href="{LINK}"' in html

    text = render_text("Mi tablero", panels, LINK)
    assert "Ventas <b> (Este mes)\ncliente | total\n" in text
    assert "Total\nVentas netas: $10." in text and LINK in text
