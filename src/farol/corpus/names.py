"""Lista curada de prenomes brasileiros.

O provider ``pt_BR`` do Faker embarca uma lista pequena (~282 prenomes) que
inclui alguns nomes anglófonos (Liam, Kevin...). Para o corpus sintético isso
gera dois problemas: prenomes pouco realistas e, sobretudo, alta colisão de
nomes entre sujeitos — o que prejudica a atribuição de vazamentos no gabarito
e a detecção por correspondência parcial (RF06). Esta lista curada mitiga ambos
mantendo a geração determinística (RNF03).
"""

_MASCULINOS = (
    "Miguel", "Arthur", "Gael", "Théo", "Heitor", "Davi", "Bernardo", "Gabriel",
    "Samuel", "Pedro", "Lucas", "Rafael", "Bruno", "Felipe", "Gustavo", "Thiago",
    "Rodrigo", "Marcelo", "Ricardo", "Eduardo", "Fernando", "Leonardo", "Vinícius",
    "Matheus", "João", "José", "Antônio", "Francisco", "Carlos", "Paulo", "Marcos",
    "Luiz", "Sérgio", "André", "Diego", "Fábio", "Guilherme", "Henrique", "Renato",
    "Alexandre", "Daniel", "Márcio", "Roberto", "Wesley", "Anderson", "Douglas",
    "Cauã", "Enzo", "Lorenzo", "Benício", "Murilo", "Otávio", "Nicolas", "Caio",
    "Igor", "Vitor", "Emanuel", "Leandro", "Everton", "Wellington", "Jefferson",
    "Alan", "Elias", "Cristiano", "Adriano", "Cláudio", "Nelson", "Wagner",
    "Osvaldo", "Raimundo", "Sebastião", "Geraldo", "Benedito", "Jorge",
)

_FEMININOS = (
    "Alice", "Sophia", "Helena", "Valentina", "Laura", "Maria", "Heloísa",
    "Manuela", "Cecília", "Luísa", "Isabella", "Júlia", "Lívia", "Beatriz",
    "Marina", "Fernanda", "Juliana", "Camila", "Mariana", "Ana", "Patrícia",
    "Aline", "Amanda", "Bruna", "Carolina", "Débora", "Gabriela", "Larissa",
    "Letícia", "Natália", "Priscila", "Renata", "Sabrina", "Tatiane", "Vanessa",
    "Adriana", "Cláudia", "Cristina", "Daniela", "Eliane", "Fabiana", "Simone",
    "Sandra", "Rosa", "Rita", "Luana", "Jéssica", "Bianca", "Carla", "Elaine",
    "Márcia", "Regina", "Vera", "Sônia", "Terezinha", "Rosana", "Luciana",
    "Viviane", "Michele", "Andréia", "Kelly", "Raquel", "Isadora", "Yasmin",
    "Clarice", "Antônia", "Francisca", "Josefa", "Aparecida", "Nice",
)

NOMES_BR: tuple[str, ...] = _MASCULINOS + _FEMININOS
