import math
import re
import unicodedata
import ast
import operator as op
from collections import Counter, defaultdict

def norm(s: str) -> str:
	# normalizar acentos para tokenizar de forma estable.
	s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
	return re.sub(r"[^a-z0-9\s]", " ", s.lower())

def tokens(text: str) -> list[str]:
	t = norm(text).split()
	# Simplificación de plurales
	return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in t]


# Weights de 1 a 3
def vocab() -> dict[str, dict[str, int]]:
	m = {
		# álgebra
		"algebra":3,"ecuacion":3,"ecuaciones":3,"variable":2,"polinomio":2,"factorizar":2,
		"sistema":2,"lineal":2,"cuadratica":3,"raiz":2,"exponente":2,"logaritmo":2,
		# aritmética
		"suma":2,"resta":2,"multiplicacion":2,"division":2,"porcentaje":2,"proporcion":2,
		"fraccion":2,"decimal":2,"entero":2,"primo":2,"mcm":2,"mcd":2,
		# geometría
		"triangulo":2,"circulo":2,"radio":2,"diametro":2,"perimetro":2,"area":3,"volumen":2,
		"pitagoras":3,"angulo":2,"grados":1,"radian":1,"poligono":1,
		# cálculo / prob
		"derivada":3,"integral":3,"limite":3,"serie":2,"secuencia":1,"probabilidad":2,
		"estadistica":2,"media":2,"mediana":2,"moda":2,"varianza":2,"desviacion":2,
		# otros
		"matriz":2,"determinante":2,"vector":2,"funcion":3,"dominio":1,"rango":1,
		"inecuacion":2,"logica":1
	}

	h = {
		"historia":3,"cronologia":2,"epoca":1,"periodo":1,"revolucion":3,"independencia":3,
		"imperio":2,"colonia":2,"conquista":2,"edad":1,"media":1,"moderna":1,"antigua":1,
		"renacimiento":2,"ilustracion":2,"industrial":2,"feudalismo":1,"absolutismo":1,
		"constitucion":2,"reforma":2,"guerra":3,"tratado":2,"batalla":2,"monarquia":2,
		"republica":2,"virreinato":2,"mestizaje":1,"civilizacion":2,"mesoamerica":2,
		"azteca":2,"maya":2,"inca":2,"roma":2,"grecia":2,"egipto":2,"medieval":1,
		"nazismo":2,"fascismo":2,"liberalismo":1,"ilustrado":1,"francesa":3,"mexico":2,
		"porfiriato":2,"madero":1,"hidalgo":2,"morelos":1,"juarez":2,"cortes":1,
		"colombo":1,"1492":2,"1810":2,"1910":2
	}

	c = {
		"ciencia":2,"cientifico":1,"metodo":2,"hipotesis":1,"experimento":2,"teoria":2,
		"biologia":2,"quimica":2,"fisica":2,"geologia":1,"astronomia":2,"ecologia":1,
		"celula":2,"adn":2,"evolucion":2,"fotosintesis":2,"bacteria":1,"enzima":1,
		"atomos":2,"molecula":2,"enlace":2,"acido":2,"base":2,"ph":2,"oxidacion":2,
		"energia":3,"fuerza":3,"aceleracion":2,"masa":2,"velocidad":2,"trabajo":1,"potencia":1,
		"temperatura":2,"presion":2,"densidad":2,"circuito":2,"voltaje":2,"corriente":2,
		"resistencia":2,"newton":2,"ohm":2,"joule":1,"watt":1,"hercio":1,
		"gravedad":2,"planeta":1,"orbita":1,"ecosistema":1
	}

	k = {
		"cocina":3,"receta":3,"ingrediente":2,"hornear":2,"hervir":2,"freir":2,"asar":2,
		"saltear":2,"amasar":2,"marinar":2,"sazonar":2,"cortar":1,"picar":1,"mezclar":2,
		"batir":2,"horno":2,"sarten":1,"olla":1,"cuchillo":1,"espatula":1,"temperatura":2,
		"tiempo":1,"gramo":2,"kilogramo":1,"litro":2,"mililitro":2,"taza":2,"cucharada":2,
		"cucharadita":2,"sal":2,"azucar":2,"harina":2,"levadura":2,"mantequilla":2,"huevo":2,
		"leche":2,"aceite":2,"vinagre":1,"ajo":1,"cebolla":1,"tomate":1,"pimienta":2,
		"horneado":2,"gluten":1,"glaseado":1,"caldo":1,"sofrito":1,"mise":1,"place":1
	}

	return {"Matematicas": m, "Historia": h, "Ciencias": c, "Cocina": k}

VOCABS = vocab()

# scoring
def score_topic(tok: list[str], topic_vocab: dict[str, int]) -> int:
	cnt = Counter(tok)
	return sum(topic_vocab.get(w, 0) * cnt[w] for w in cnt)

def classify(paragraph: str) -> dict:
	tok = tokens(paragraph)
	raw = {t: score_topic(tok, v) for t, v in VOCABS.items()}
	total = sum(raw.values())
	perc = {t: (0.0 if total == 0 else 100.0 * raw[t] / total) for t in raw}
	best = max(raw, key=raw.get) if raw else None
	return {"tokens": tok, "raw_scores": raw, "percents": perc, "topic": best}

# Resolver
# Matemáticas: evluacion con eval de expresión aritmética básica
ALLOWED_OPS = {
	ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
	ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod, ast.FloorDiv: op.floordiv
}
def _eval_ast(node):
	if isinstance(node, ast.Num):  # type: ignore[deprecated]
		return node.n
	if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPS:
		return ALLOWED_OPS[type(node.op)](_eval_ast(node.operand))
	if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPS:
		return ALLOWED_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
	raise ValueError("Operacion no permitida")

def solve_math(text: str):
    # Buscar expresiones matemáticas simples
    m = re.search(r"([0-9\.\s\+\-\*/%\^()\[\]]+)", text.replace("^", "**"))
    if not m:
        return None

    expr = m.group(1).strip()
    # Agregar un paréntesis de cierre si faltan
    if expr.count("(") > expr.count(")"):
        expr += ")" * (expr.count("(") - expr.count(")"))

    try:
        tree = ast.parse(expr, mode="eval")
        result = float(_eval_ast(tree.body))
        return round(result, 6)
    except Exception:
        return None

# Historia: mini base de hechos
H_FACTS = {
	"revolucion francesa": 1789,
	"independencia de mexico": 1810,
	"revolucion mexicana": 1910,
	"descubrimiento de america": 1492
}
def solve_history(text: str):
	s = norm(text)
	for k, v in H_FACTS.items():
		if k in s:
			return f"{k.title()}: {v}"
	return None

# Ciencias: F = m * a o v = d / t
def solve_science(text: str):
	s = norm(text)
	# F = m*a
	m = re.search(r"m\s*=?\s*([0-9]+(?:\.[0-9]+)?)\s*(kg)?", s)
	a = re.search(r"a\s*=?\s*([0-9]+(?:\.[0-9]+)?)\s*(m/s\^?2|m\/s2)?", s)
	if "fuerza" in s or "f=" in s or ("masa" in s and "aceleracion" in s):
		if m and a:
			masa = float(m.group(1)); acel = float(a.group(1))
			return f"F = {masa*acel:.6f} N"
	# v = d / t
	d = re.search(r"d\s*=?\s*([0-9]+(?:\.[0-9]+)?)\s*(m|km)?", s)
	t = re.search(r"t\s*=?\s*([0-9]+(?:\.[0-9]+)?)\s*(s|h)?", s)
	if "velocidad" in s or "v=" in s or ("distancia" in s and "tiempo" in s):
		if d and t:
			dist = float(d.group(1)); time = float(t.group(1))
			v = dist / time if time != 0 else math.inf
			return f"v = {v:.6f} unidades/tiempo"
	return None

# Cocina: conversión °C↔°F o escalado simple "xN"
def solve_cooking(text: str):
	s = text
	c2f = re.search(r"(\-?\d+(?:\.\d+)?)\s*°?\s*C", s, re.I)
	f2c = re.search(r"(\-?\d+(?:\.\d+)?)\s*°?\s*F", s, re.I)
	if c2f:
		c = float(c2f.group(1)); f = c * 9/5 + 32
		return f"{c}°C = {round(f,2)}°F"
	if f2c:
		f = float(f2c.group(1)); c = (f - 32) * 5/9
		return f"{f}°F = {round(c,2)}°C"
	scale = re.search(r"x\s*([0-9]+(?:\.[0-9]+)?)", s, re.I)
	grams = re.findall(r"(\d+(?:\.\d+)?)\s*(g|gramos)\s+de\s+([a-záéíóú]+)", s, re.I)
	if scale and grams:
		k = float(scale.group(1))
		out = [f"{ing}: {round(float(q)*k,2)} g" for q, _, ing in grams]
		return "Escalado: " + ", ".join(out)
	return None


def solve_one(paragraph: str, topic: str):
	if topic == "Matematicas":
		return solve_math(paragraph)
	if topic == "Historia":
		return solve_history(paragraph)
	if topic == "Ciencias":
		return solve_science(paragraph)
	if topic == "Cocina":
		return solve_cooking(paragraph)
	return None


def analizar(parrafo: str) -> dict:
	cls = classify(parrafo)
	cls["solve"] = solve_one(parrafo, cls["topic"]) if cls["topic"] else None
	# Porcentaje del tema ganador 
	cls["percent_topic"] = None if not cls["topic"] else round(cls["percents"][cls["topic"]], 2)
	return cls

# ejemplo de uso
if __name__ == "__main__":
	ejemplos = [
		"Calcula 3*(5+2) y el perimetro del triangulo.",
		"La Revolución Francesa marco 1789 y la Ilustración en Europa.",
		"Con masa m=2 kg y aceleracion a=3 m/s2, hallar la fuerza.",
		"Hornear a 180°C y usar 200 g de harina, 100 g de azucar x2."
	]
	for e in ejemplos:
		r = analizar(e)
		print("\nTexto:", e)
		print("Tema:", r["topic"])
		print("Scores:", r["raw_scores"])
		print("Percents:", {k: round(v,2) for k,v in r["percents"].items()})
		print("Coincidencia:", r["percent_topic"], "%")
		print("Solucion:", r["solve"])
