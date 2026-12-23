import pytest

from app.agent.writes import asks_to_write


@pytest.mark.parametrize(
    "question",
    [
        "Elimina los 10 usuarios con mas ventas",
        "Borra las facturas de ayer",
        "Cambia la fecha de la tabla factura",
        "¿Puedes actualizar el precio?",
        "Bórrame todo",
        "Añade un cliente",
        "DROP TABLE facturas",
        "Please delete last month",
    ],
)
def test_pide_cambiar_datos(question: str) -> None:
    assert asks_to_write(question)


@pytest.mark.parametrize(
    "question",
    [
        "¿Qué clima hace hoy?",
        "Productos eliminados este mes",
        "¿Cuándo fue la última actualización?",
        "Cuéntame un chiste",
        "Ventas canceladas por ciudad",
    ],
)
def test_no_pide_cambiar_datos(question: str) -> None:
    assert not asks_to_write(question)
