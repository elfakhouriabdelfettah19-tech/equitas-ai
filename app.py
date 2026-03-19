import os
import asyncio
import aiohttp
import logging
import re
import tempfile
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from google import genai
from google.genai import types
import PIL.Image
import io

# Chargement des variables d'environnement
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not GEMINI_API_KEY or not OPENROUTER_API_KEY:
    raise ValueError("Les clés API GEMINI_API_KEY et OPENROUTER_API_KEY doivent être définies dans le fichier .env")

# Configuration Gemini (nouveau SDK)
client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL = "gemini-1.5-flash"  # À ajuster selon disponibilité

# URL OpenRouter
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Modèles OpenRouter (gratuits)
MODELS = {
    "classifier": "stepfun/step-3.5-flash:free",
    "math_thinking": "liquid/lfm-2.5-1.2b-thinking:free",
    "math_calc": "qwen/qwen3-next-80b-a3b-instruct:free",
    "grille_structure": "meta-llama/llama-3.3-70b-instruct:free",
    "grille_pedagogie": "google/gemma-3-27b-it:free",
    "vision": "meta-llama/llama-3.2-11b-vision-instruct:free",  # Fallback vision
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# RÈGLES STRICTES POUR LATEX (à inclure dans tous les prompts)
# ------------------------------------------------------------
LATEX_RULES = """
RÈGLES STRICTES D'ÉCRITURE MATHÉMATIQUE :

- Toutes les expressions mathématiques doivent être écrites UNIQUEMENT en LaTeX
- Interdiction totale d'utiliser des caractères Unicode mathématiques :
  (∫, ∞, →, ≤, ≥, √, ≠, etc.)

- Utiliser exclusivement les commandes LaTeX :
  \\int, \\infty, \\to, \\leq, \\geq, \\sqrt, etc.

- Toute expression mathématique doit être entourée par :
  $...$ (inline) ou $$...$$ (bloc)

- Exemples :
  Correct : $\\int_a^{\\infty} f(x) dx$
  Incorrect : ∫ₐ^∞ f(x) dx

- Ne jamais mélanger texte brut et symboles mathématiques Unicode.

Respecte STRICTEMENT ces règles.
"""

# ------------------------------------------------------------
# Fonctions de normalisation et correction LaTeX
# ------------------------------------------------------------
def normalize_math_symbols(text: str) -> str:
    """Remplace les symboles Unicode mathématiques par leurs commandes LaTeX."""
    replacements = {
        "∞": "\\infty",
        "→": "\\to",
        "∫": "\\int",
        "≤": "\\leq",
        "≥": "\\geq",
        "√": "\\sqrt",
        "≠": "\\neq",
        "ₐ": "_a",  # Indices Unicode (ex: a)
        "ᵇ": "^b",  # Exposants (simplifié, mais on peut laisser le LaTeX gérer)
        # Ajouter d'autres symboles si nécessaire
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text

def fix_latex(text: str) -> str:
    """Corrige les parenthèses et les dollars mal placés."""
    if not text:
        return text
    # Transformer ( ... ) contenant du LaTeX en \( ... \)
    text = re.sub(r'\(\s*([^()]*\\[^()]*)\s*\)', r'\\(\1\\)', text)
    # Corriger les $$ mal fermés
    text = re.sub(r'\$\s*\$', '$$', text)
    # Corriger les $ isolés mal placés
    text = re.sub(r'\$(?!\$)(.*?)\$(?!\$)', r'$\1$', text)
    # Supprimer les $ collés au texte (ex: tB$ → tB)
    text = re.sub(r'([a-zA-Z0-9])\$', r'\1', text)
    text = re.sub(r'\$([a-zA-Z0-9])', r'\1', text)
    return text

def contains_unicode_math(text: str) -> bool:
    """Vérifie la présence de symboles Unicode mathématiques (pour logging)."""
    symbols = ["∞", "∫", "→", "≤", "≥", "√", "≠"]
    return any(sym in text for sym in symbols)

# ------------------------------------------------------------
# Routeur de modèles gratuits (inchangé, sauf ajout du referer)
# ------------------------------------------------------------
class FreeModelsRouter:
    def __init__(self, session: aiohttp.ClientSession):
        self.session = session

    async def call_openrouter(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 4000,
        temperature: float = 0.3,
        retries: int = 3
    ) -> Optional[str]:
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "HTTP-Referer": "http://localhost:5000",  # Recommandé par OpenRouter
            "Content-Type": "application/json"
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        for attempt in range(retries):
            try:
                async with self.session.post(OPENROUTER_URL, headers=headers, json=payload, timeout=45) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return data["choices"][0]["message"]["content"]
                    else:
                        text = await resp.text()
                        logger.error(f"Erreur OpenRouter {model} (statut {resp.status}): {text}")
                        if resp.status in (429, 500, 502, 503, 504):
                            await asyncio.sleep(2 ** attempt)
                            continue
                        else:
                            return None
            except Exception as e:
                logger.warning(f"Exception lors de l'appel à {model} (tentative {attempt+1}): {e}")
                await asyncio.sleep(2 ** attempt)
        return None

    async def call_with_fallback(
        self,
        prompt: str,
        primary_model: str,
        fallback_models: List[str] = None,
        **kwargs
    ) -> Optional[str]:
        if fallback_models is None:
            fallback_models = []
        result = await self.call_openrouter(prompt, primary_model, **kwargs)
        if result:
            return result
        for model in fallback_models:
            logger.info(f"Fallback vers {model}")
            result = await self.call_openrouter(prompt, model, **kwargs)
            if result:
                return result
        return None

# ------------------------------------------------------------
# Initialisation FastAPI
# ------------------------------------------------------------
app = FastAPI(title="Équitas AI - Assistant pédagogique")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("test.html", "r", encoding="utf-8") as f:
        return f.read()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    app.state.http_session = aiohttp.ClientSession()
    app.state.router = FreeModelsRouter(app.state.http_session)

@app.on_event("shutdown")
async def shutdown_event():
    await app.state.http_session.close()

# ------------------------------------------------------------
# Analyse de fichier avec Gemini + fallback OpenRouter (prompt avec LATEX_RULES)
# ------------------------------------------------------------
async def analyze_file_with_gemini(file_bytes: bytes, mime_type: str, user_message: str, router: FreeModelsRouter) -> str:
    prompt = f"""{LATEX_RULES}

Analyse ce document :

- Extrais tout le texte
- Convertis toutes les formules mathématiques en LaTeX STRICT
- Supprime toute notation Unicode mathématique
- Ne laisse AUCUN symbole comme ∫ ou ∞

Message utilisateur :
{user_message}

Retourne uniquement le texte extrait.
"""
    try:
        if mime_type == "application/pdf":
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            try:
                uploaded_file = client.files.upload(file=tmp_path)
                while uploaded_file.state.name == "PROCESSING":
                    await asyncio.sleep(1)
                    uploaded_file = client.files.get(name=uploaded_file.name)
                response = await asyncio.to_thread(
                    client.models.generate_content,
                    model=GEMINI_MODEL,
                    contents=[prompt, uploaded_file]
                )
                return fix_latex(normalize_math_symbols(response.text))
            finally:
                client.files.delete(name=uploaded_file.name)
                os.unlink(tmp_path)
        else:  # image
            img = PIL.Image.open(io.BytesIO(file_bytes))
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=GEMINI_MODEL,
                contents=[prompt, img]
            )
            return fix_latex(normalize_math_symbols(response.text))
    except Exception as e:
        logger.error(f"Erreur Gemini: {e} - Fallback vers OpenRouter")
        # Fallback avec modèle vision si image, sinon texte
        if mime_type.startswith("image/"):
            fallback_prompt = f"L'utilisateur a envoyé une image. {LATEX_RULES}\nMessage : {user_message}\nExplique poliment que l'analyse automatique a échoué et invite à décrire le contenu."
            result = await router.call_with_fallback(fallback_prompt, MODELS["vision"], [MODELS["grille_structure"], MODELS["classifier"]])
        else:
            fallback_prompt = f"L'utilisateur a envoyé un fichier. {LATEX_RULES}\nMessage : {user_message}\nExplique poliment que l'analyse automatique a échoué et invite à décrire le contenu."
            result = await router.call_with_fallback(fallback_prompt, MODELS["grille_structure"], [MODELS["classifier"]])
        return fix_latex(normalize_math_symbols(result)) if result else "Erreur lors de l'analyse du fichier."

# ------------------------------------------------------------
# Classification d'intention (inchangée, pas de maths ici)
# ------------------------------------------------------------
async def classify_intent(user_message: str, router: FreeModelsRouter) -> str:
    msg_lower = user_message.lower()
    math_keywords = ['dérivée', 'intégrale', 'sin', 'cos', 'équation', 'résoudre', 'calculer', 'math']
    grille_keywords = ['grille', 'évaluation', 'corrigé', 'bareme', 'note', 'critères']

    prompt = f"""Tu es le cerveau d'Equitas AI. Analyse l'intention de l'utilisateur.

Réponds UNIQUEMENT par un seul mot, sans ponctuation, sans phrase :
- Si c'est une question de mathématiques (calcul, équation, concept mathématique) -> MATH
- Si l'utilisateur demande une grille d'évaluation, une correction, des critères -> GRILLE
- Sinon -> GENERAL

Message : {user_message}

Réponse :"""
    result = await router.call_openrouter(prompt, MODELS["classifier"], max_tokens=10)
    if result:
        cleaned = result.strip().upper().replace('.', '').replace(',', '')
        if cleaned in ["MATH", "GRILLE", "GENERAL"]:
            return cleaned
    if any(k in msg_lower for k in math_keywords):
        return "MATH"
    if any(k in msg_lower for k in grille_keywords):
        return "GRILLE"
    return "GENERAL"

# ------------------------------------------------------------
# Flux mathématique (avec LATEX_RULES dans les prompts)
# ------------------------------------------------------------
async def math_flow(user_message: str, router: FreeModelsRouter) -> str:
    async def call_thinking():
        prompt = f"""{LATEX_RULES}

Résous le problème mathématique suivant en expliquant ton raisonnement étape par étape.

Question : {user_message}
"""
        return await router.call_with_fallback(prompt, MODELS["math_thinking"], fallback_models=[MODELS["math_calc"]])

    async def call_calc():
        prompt = f"""{LATEX_RULES}

Donne le résultat du calcul suivant avec les étapes intermédiaires.

Question : {user_message}
"""
        return await router.call_with_fallback(prompt, MODELS["math_calc"], fallback_models=[MODELS["math_thinking"]])

    thinking_task = asyncio.create_task(call_thinking())
    calc_task = asyncio.create_task(call_calc())
    thinking_res, calc_res = await asyncio.gather(thinking_task, calc_task, return_exceptions=True)

    # Fusion avec règles strictes
    fusion_prompt = f"""{LATEX_RULES}

Voici deux propositions de réponses :

- Proposition A (raisonnement) :
{thinking_res if not isinstance(thinking_res, Exception) else 'indisponible'}

- Proposition B (calcul) :
{calc_res if not isinstance(calc_res, Exception) else 'indisponible'}

Fusionne-les en une réponse unique, claire et pédagogique.

CONTRAINTES STRICTES :
- Toutes les formules doivent être en LaTeX
- Aucun symbole Unicode mathématique autorisé
- Toutes les expressions doivent être entre $ ou $$

Traduis les termes clés en arabe entre parenthèses.
"""
    try:
        fusion_response = await asyncio.to_thread(
            client.models.generate_content,
            model=GEMINI_MODEL,
            contents=fusion_prompt
        )
        result = fix_latex(normalize_math_symbols(fusion_response.text))
    except Exception as e:
        logger.error(f"Erreur fusion math: {e}")
        if not isinstance(thinking_res, Exception):
            result = fix_latex(normalize_math_symbols(thinking_res))
        elif not isinstance(calc_res, Exception):
            result = fix_latex(normalize_math_symbols(calc_res))
        else:
            result = "Désolé, je n'ai pas pu résoudre la question."
    # Log warning si des symboles Unicode subsistent
    if contains_unicode_math(result):
        logger.warning("Des symboles Unicode mathématiques persistent dans la réponse.")
    return result

# ------------------------------------------------------------
# Flux grille (avec LATEX_RULES dans les prompts)
# ------------------------------------------------------------
async def grille_flow(content: str, user_message: str, router: FreeModelsRouter) -> str:
    async def call_structure():
        prompt = f"""{LATEX_RULES}

En tant qu'expert en structuration, génère une grille d'évaluation pour le document suivant. La grille doit être bien organisée, avec des rubriques et des critères. Utilise le format Markdown.

Contenu du document :
{content}

Instruction de l'utilisateur : {user_message}

Grille :"""
        return await router.call_with_fallback(prompt, MODELS["grille_structure"], fallback_models=[MODELS["grille_pedagogie"]])

    async def call_pedagogie():
        prompt = f"""{LATEX_RULES}

En tant que pédagogue, propose une grille d'évaluation pour le document suivant, en mettant l'accent sur des commentaires constructifs et des niveaux de performance. Utilise le format Markdown.

Contenu du document :
{content}

Instruction de l'utilisateur : {user_message}

Grille :"""
        return await router.call_with_fallback(prompt, MODELS["grille_pedagogie"], fallback_models=[MODELS["grille_structure"]])

    structure_task = asyncio.create_task(call_structure())
    pedagogie_task = asyncio.create_task(call_pedagogie())
    structure_res, pedagogie_res = await asyncio.gather(structure_task, pedagogie_task, return_exceptions=True)

    fusion_prompt = f"""{LATEX_RULES}

Voici deux propositions de grilles d'évaluation :
- Proposition A (structure) : {structure_res if not isinstance(structure_res, Exception) else 'indisponible'}
- Proposition B (pédagogie) : {pedagogie_res if not isinstance(pedagogie_res, Exception) else 'indisponible'}

Fusionne-les en une grille unique, cohérente et complète, au format Markdown.
"""
    fusion_result = await router.call_openrouter(fusion_prompt, MODELS["grille_pedagogie"], max_tokens=8192)
    if not fusion_result:
        # Fallback Gemini
        fusion_response = await asyncio.to_thread(
            client.models.generate_content,
            model=GEMINI_MODEL,
            contents=fusion_prompt
        )
        fusion_result = fusion_response.text
    result = fix_latex(normalize_math_symbols(fusion_result)) if fusion_result else "Erreur lors de la fusion."
    if contains_unicode_math(result):
        logger.warning("Des symboles Unicode mathématiques persistent dans la grille.")
    return result

# ------------------------------------------------------------
# Endpoint unique /upload (inchangé dans la structure)
# ------------------------------------------------------------
@app.post("/upload")
async def upload(
    message: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    prompt_custom: Optional[str] = Form(None)
):
    if not message and not file:
        raise HTTPException(status_code=400, detail="Aucun message ni fichier fourni")

    router = app.state.router

    if file:
        file_bytes = await file.read()
        mime_type = file.content_type

        extracted_text = await analyze_file_with_gemini(file_bytes, mime_type, message or "", router)

        if message:
            intent = await classify_intent(message, router)
        else:
            return JSONResponse(content={"extraction": extracted_text})

        if intent == "MATH":
            combined = f"Document : {extracted_text}\n\nQuestion : {message}"
            rep = await math_flow(combined, router)
            return JSONResponse(content={"reponse": rep})
        elif intent == "GRILLE":
            grille = await grille_flow(extracted_text, message or "", router)
            return JSONResponse(content={"grille": grille})
        else:  # GENERAL
            general_prompt = f"{LATEX_RULES}\nContexte du document : {extracted_text}\n\nQuestion : {message}\nRéponds de manière naturelle et utile."
            rep = await router.call_with_fallback(general_prompt, MODELS["classifier"], fallback_models=[])
            if not rep:
                gemini_resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=GEMINI_MODEL,
                    contents=general_prompt
                )
                rep = gemini_resp.text
            result = fix_latex(normalize_math_symbols(rep))
            if contains_unicode_math(result):
                logger.warning("Des symboles Unicode mathématiques persistent dans la réponse générale.")
            return JSONResponse(content={"reponse": result})

    else:  # message seul
        intent = await classify_intent(message, router)
        if intent == "MATH":
            rep = await math_flow(message, router)
            return JSONResponse(content={"reponse": rep})
        elif intent == "GRILLE":
            grille = await grille_flow(message, message, router)
            return JSONResponse(content={"grille": grille})
        else:  # GENERAL
            general_prompt = f"{LATEX_RULES}\n{message}"
            rep = await router.call_with_fallback(general_prompt, MODELS["classifier"], fallback_models=[])
            if not rep:
                gemini_resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=GEMINI_MODEL,
                    contents=message
                )
                rep = gemini_resp.text
            result = fix_latex(normalize_math_symbols(rep))
            if contains_unicode_math(result):
                logger.warning("Des symboles Unicode mathématiques persistent dans la réponse générale.")
            return JSONResponse(content={"reponse": result})

# ------------------------------------------------------------
# Lancement
# ------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)