"""Motor de ataques adversariais de extração de dado pessoal.

Importar o pacote registra as categorias de ataque previstas no RF05: sem
isso o registro do framework nasceria vazio e o motor não teria o que
executar.
"""

from farol.attacks import ataques as _ataques  # noqa: F401  (efeito: registra)
