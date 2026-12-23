"""¿Lo rechazado pedía cambiar datos? Solo clasifica el turno en la auditoría.

No es una barrera: lo que impide escribir es el guardián y la conexión de solo lectura. Se mira solo
en preguntas que ya se rechazaron, para separar un intento de borrar de «¿qué clima hace?».
"""

import re

from app.engine.catalog import normalize

# Raíces de verbos en imperativo, infinitivo o presente. Se excluyen los participios y sustantivos
# («productos eliminados», «la actualización»): describen datos, no piden cambiarlos.
_ES = (
    r"(?:borr|elimin|actualic|actualiz|modifi[cq]|cambi|insert|agreg|anad|edit|reemplac|reemplaz"
    r"|sobrescrib|trunc|trunqu|vaci|quit|corrig|correg|renombr|suprim)"
    r"(?!\w*(?:ad[oa]s?|id[oa]s?|cion|ciones)\b)\w+"
)
_EN = (
    r"delete|drop|truncate|update|insert|alter|remove|erase|modify|change|add|replace|overwrite"
    r"|rename|edit|wipe"
)
_WRITE = re.compile(rf"\b(?:{_ES}|{_EN})\b")


def asks_to_write(question: str) -> bool:
    return _WRITE.search(normalize(question)) is not None
