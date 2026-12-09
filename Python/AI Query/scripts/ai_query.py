#!/usr/bin/env python3
"""
ai_query.py — Pose une question à un modèle d'IA (API compatible OpenAI).

Usage :
    ?? quelle est la différence entre TCP et UDP     (via l'alias zsh, voir docs/)
    echo "?? ta question" | python3 scripts/ai_query.py

Gestion des profils (un profil = une clé API + un modèle + une URL d'API) :
    ?? --add               ajoute un profil (questions interactives)
    ?? --show              affiche la config en cours (clés masquées)
    ?? --select            menu des clés installées : Tab pour naviguer, Entrée pour activer
    ?? --remove [nom]      supprime un profil (avec confirmation)
    ?? --models            liste les modèles accessibles avec le profil actif

Gestion des fournisseurs (proposés par --add) :
    ?? --providers         liste les fournisseurs et leurs modèles enregistrés
    ?? --add-provider      ajoute un fournisseur (nom, libellé, URL, modèles)
    ?? --add-model [fourn] ajoute un modèle à la liste d'un fournisseur
    ?? --help              affiche cette aide

Les profils sont stockés dans profiles.yaml à la racine du projet
(droits 600, ignoré par git). Les clés ne sont JAMAIS écrites dans ce script.
Au premier lancement, un ancien profiles.json est converti en YAML ; à défaut,
la clé FIREWORKS_API_KEY du fichier .env est importée comme profil "fireworks".

Seule dépendance : PyYAML (paquet Fedora python3-pyyaml).
"""

import getpass
import json
import os
import re
import select
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import yaml
except ImportError:  # message clair plutôt qu'un traceback
    sys.exit("Erreur : PyYAML manquant. Installe-le avec : sudo dnf install python3-pyyaml")

# --- Complétion avec la touche Tab -------------------------------------------
# readline (GNU readline sur Fedora) améliore input() : quand une question propose
# des choix, chaque Tab affiche le choix suivant (Maj+Tab : le précédent).
# Si des lettres sont déjà tapées, Tab ne parcourt que les choix qui commencent ainsi.
try:
    import readline
except ImportError:  # pas de readline (rare sous Linux) : input() simple, sans Tab
    readline = None

_choices: list = []  # choix proposés à Tab pour la question en cours


def _complete(text: str, state: int):
    """Fonction appelée par readline à chaque Tab : renvoie le state-ième choix."""
    matches = [c for c in _choices if c.lower().startswith(text.lower())]
    return matches[state] if state < len(matches) else None


if readline is not None:
    readline.set_completer(_complete)
    readline.set_completer_delims("")              # toute la ligne = le texte à compléter
    readline.parse_and_bind("tab: menu-complete")  # Tab : choix suivant (au lieu d'une liste)
    readline.parse_and_bind('"\\e[Z": menu-complete-backward')  # Maj+Tab : choix précédent


def ask(prompt: str, choices=()) -> str:
    """input() dont la touche Tab parcourt `choices` (aucun choix : Tab ne fait rien)."""
    global _choices
    _choices = [str(c) for c in choices]
    try:
        return input(prompt)
    finally:
        _choices = []

# --- Configuration -----------------------------------------------------------

# Racine du projet = dossier parent de scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"          # ancien format (une seule clé)
LEGACY_JSON = PROJECT_ROOT / "profiles.json"  # format intermédiaire (converti en YAML)
CONFIG_FILE = PROJECT_ROOT / "profiles.yaml"  # format actuel (plusieurs profils)

# Valeurs par défaut : Fireworks (endpoint compatible OpenAI)
DEFAULT_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/deepseek-v4p1-flash"

# Fournisseurs connus, proposés par --add : nom -> (libellé, URL compatible OpenAI).
# Le script ajoute "/chat/completions" (questions) ou "/models" (liste) à l'URL.
PROVIDERS = {
    "claude":      ("Anthropic (Claude)",       "https://api.anthropic.com/v1"),
    "gemini":      ("Google (Gemini)",          "https://generativelanguage.googleapis.com/v1beta/openai"),
    "openai":      ("OpenAI (GPT)",             "https://api.openai.com/v1"),
    "mistral":     ("Mistral AI",               "https://api.mistral.ai/v1"),
    "deepseek":    ("DeepSeek",                 "https://api.deepseek.com"),
    "grok":        ("xAI (Grok)",               "https://api.x.ai/v1"),
    "perplexity":  ("Perplexity (Sonar)",       "https://api.perplexity.ai"),
    "groq":        ("Groq",                     "https://api.groq.com/openai/v1"),
    "cerebras":    ("Cerebras",                 "https://api.cerebras.ai/v1"),
    "openrouter":  ("OpenRouter (multi)",       "https://openrouter.ai/api/v1"),
    "together":    ("Together AI (multi)",      "https://api.together.ai/v1"),
    "fireworks":   ("Fireworks AI (multi)",     DEFAULT_BASE_URL),
    "huggingface": ("Hugging Face (multi)",     "https://router.huggingface.co/v1"),
    "ollama":      ("Ollama, local (clé libre)", "http://localhost:11434/v1"),
}

# Noms alternatifs : « ?? --add » puis nom « anthropic » propose l'URL de Claude, etc.
PROVIDER_ALIASES = {"anthropic": "claude", "google": "gemini", "xai": "grok",
                    "gpt": "openai", "chatgpt": "openai", "hf": "huggingface"}

PREFIX = "??"

# Codes de sortie (voir docs/ai-query.md)
EXIT_OK, EXIT_USAGE, EXIT_NO_KEY, EXIT_HTTP, EXIT_NETWORK, EXIT_EMPTY = range(6)
EXIT_CANCEL = 130  # Ctrl-C, convention shell


# --- Lecture de l'ancien .env (pour la migration) ----------------------------

def load_env(path: Path) -> None:
    """Lit un fichier .env simple (CLE=valeur) et remplit os.environ.

    Les variables déjà définies dans l'environnement ne sont pas écrasées.
    Les lignes vides et les commentaires (#) sont ignorés.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        # Retire d'éventuels guillemets autour de la valeur
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


# --- Profils : lecture / écriture de profiles.yaml ---------------------------

CONFIG_HEADER = """\
# Profils de ?? (scripts/ai_query.py) — fichier privé : droits 600, ignoré par git.
# providers : fournisseurs ajoutés (?? --add-provider) et modèles mémorisés (?? --add-model).
# profiles  : champs obligatoires de chaque profil : description, base_url, model, api_key.
# Gestion : ?? --add | --show | --select | --remove | --providers
"""


def save_config(config: dict) -> None:
    """Écrit profiles.yaml avec les droits 600 (lisible par toi seul).

    On écrit d'abord un fichier temporaire puis on le renomme : si le script
    est interrompu au milieu, l'ancien fichier reste intact.
    Attention : les commentaires ajoutés à la main sont remplacés par l'en-tête.
    """
    tmp = CONFIG_FILE.with_suffix(".yaml.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(CONFIG_HEADER)
        # sort_keys=False : garde l'ordre des champs ; allow_unicode : accents lisibles
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True,
                       default_flow_style=False)
    os.chmod(tmp, 0o600)
    os.replace(tmp, CONFIG_FILE)


def normalize(data) -> dict:
    """Garantit la forme {"active": ..., "providers": {...}, "profiles": {...}}."""
    if not isinstance(data, dict):
        data = {}

    def named_block(key: str) -> dict:
        block = data.get(key) or {}
        if not isinstance(block, dict):
            raise ValueError(f"{CONFIG_FILE.name} : '{key}' doit être une liste d'entrées nommées")
        # Une entrée vide dans le YAML (« groq: ») est lue comme None
        return {str(k): (v if isinstance(v, dict) else {}) for k, v in block.items()}

    # Nouveau dictionnaire : fixe l'ordre des sections dans le fichier
    return {"active": data.get("active"),
            "providers": named_block("providers"),
            "profiles": named_block("profiles")}


def load_config() -> dict:
    """Charge profiles.yaml ; sinon convertit profiles.json ; sinon importe le .env."""
    if CONFIG_FILE.is_file():
        return normalize(yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")))

    # Migration 1 : l'ancien profiles.json est réécrit en YAML puis supprimé
    if LEGACY_JSON.is_file():
        config = normalize(json.loads(LEGACY_JSON.read_text(encoding="utf-8")))
        save_config(config)
        LEGACY_JSON.unlink()
        print(f"({LEGACY_JSON.name} converti en {CONFIG_FILE.name})", file=sys.stderr)
        return config

    config = normalize({})

    # Migration 2 : l'ancienne clé Fireworks du .env devient le profil "fireworks"
    load_env(ENV_FILE)
    key = os.environ.get("FIREWORKS_API_KEY", "")
    if key and not key.startswith("change-me"):
        model = os.environ.get("FIREWORKS_MODEL", DEFAULT_MODEL)
        config["profiles"]["fireworks"] = {
            "description": f"Fireworks, {model.rsplit('/', 1)[-1]} (importé du .env)",
            "base_url": DEFAULT_BASE_URL,
            "model": model,
            "api_key": key,
        }
        config["active"] = "fireworks"
        save_config(config)
        print(f"(Clé du .env importée comme profil « fireworks » dans {CONFIG_FILE.name})",
              file=sys.stderr)
    return config


def ask_required(prompt: str, default: str = "") -> str:
    """Repose la question tant que la réponse est vide (Entrée = valeur par défaut)."""
    if default:
        prompt = f"{prompt} [{default}] : "
    else:
        prompt = f"{prompt} : "
    while True:
        answer = input(prompt).strip() or default
        if answer:
            return answer
        print("  Ce champ est obligatoire.")


def valid_url(url: str) -> bool:
    """Vrai si l'URL ressemble à une URL d'API : http(s)://hôte/..."""
    parts = urllib.parse.urlparse(url)
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def valid_name(name: str) -> bool:
    """Noms de profils et de fournisseurs : lettres, chiffres, '-', '_' ou '.'."""
    return bool(re.fullmatch(r"[A-Za-z0-9_.-]+", name))


# --- Fournisseurs : liste intégrée + ajouts de profiles.yaml -----------------

def all_providers(config: dict) -> dict:
    """Fusionne PROVIDERS (intégrés) et la section 'providers' de profiles.yaml.

    Renvoie {nom: {"label": ..., "url": ..., "models": [...]}}.
    Une entrée du YAML peut compléter un fournisseur intégré (ex : ajouter
    des modèles à « claude ») ou en définir un nouveau (label + url).
    """
    merged = {name: {"label": label, "url": url, "models": []}
              for name, (label, url) in PROVIDERS.items()}
    for name, extra in config.get("providers", {}).items():
        base = merged.get(name, {"label": name, "url": "", "models": []})
        merged[name] = {
            "label": extra.get("label") or base["label"],
            "url": str(extra.get("url") or base["url"]).rstrip("/"),
            "models": [str(m) for m in (extra.get("models") or [])],
        }
    return merged


def print_providers(providers: dict) -> list:
    """Affiche la liste numérotée des fournisseurs ; renvoie [(nom, infos), ...]."""
    items = list(providers.items())
    for i, (name, info) in enumerate(items, 1):
        count = f"  ({len(info['models'])} modèle(s) enregistré(s))" if info["models"] else ""
        print(f"  {i:>2}. {name:<12} {info['label']:<26} {info['url']}{count}")
    return items


def pick_provider(config: dict, wanted=None, allow_url: bool = False):
    """Fait choisir un fournisseur (numéro, nom, alias ; ou URL si allow_url).

    Renvoie (nom, infos). Pour une URL collée, nom vaut None.
    """
    providers = all_providers(config)
    if wanted:
        key = PROVIDER_ALIASES.get(wanted.lower(), wanted.lower())
        if key in providers:
            return key, providers[key]
        print(f"Fournisseur inconnu : « {wanted} ».")
    print("Fournisseurs disponibles :")
    items = print_providers(providers)
    extra = ", ou colle l'URL d'une autre API compatible OpenAI" if allow_url else ""
    while True:
        answer = ask(f"Numéro ou nom du fournisseur (Tab pour parcourir){extra} : ",
                     providers).strip()
        key = PROVIDER_ALIASES.get(answer.lower(), answer.lower())
        if answer.isdigit() and 1 <= int(answer) <= len(items):
            return items[int(answer) - 1]
        if key in providers:
            return key, providers[key]
        if allow_url and valid_url(answer):
            return None, {"label": answer, "url": answer.rstrip("/"), "models": []}
        print("  Réponse invalide.")


def check_profiles(config: dict) -> bool:
    """Vérifie que chaque profil a une description, une URL d'API, une clé et un modèle.

    - Description manquante : on la demande (si on est dans un terminal)
      puis on enregistre.
    - URL, clé ou modèle manquant (ou URL invalide) : on ne peut pas deviner,
      on affiche ce qui manque et on renvoie False.
    """
    changed, errors = False, []
    for name, prof in config.get("profiles", {}).items():
        if not str(prof.get("description", "")).strip():
            if sys.stdin.isatty():
                prof["description"] = ask_required(
                    f"Le profil « {name} » n'a pas de description. Description")
                changed = True
            else:
                errors.append(f"{name} : description manquante")
        url = str(prof.get("base_url", "")).strip()
        if not url:
            errors.append(f"{name} : URL de l'API (base_url) manquante")
        elif not valid_url(url):
            errors.append(f"{name} : URL de l'API invalide ({url})")
        if not str(prof.get("api_key", "")).strip():
            errors.append(f"{name} : clé API manquante")
        if not str(prof.get("model", "")).strip():
            errors.append(f"{name} : modèle manquant")
    if changed:
        save_config(config)
    if errors:
        print(f"Profils incomplets dans {CONFIG_FILE} :", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        print("Corrige le fichier, ou recrée le profil (?? --add) ou supprime-le (?? --remove).",
              file=sys.stderr)
        return False
    return True


def check_providers(config: dict) -> bool:
    """Vérifie que chaque fournisseur ajouté dans profiles.yaml a une URL valide."""
    errors = [f"{name} : URL manquante ou invalide ({info['url'] or 'vide'})"
              for name, info in all_providers(config).items() if not valid_url(info["url"])]
    if errors:
        print(f"Fournisseurs incorrects dans {CONFIG_FILE} (section providers) :", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return False
    return True


def active_profile(config: dict):
    """Renvoie (nom, profil) du profil actif, ou (None, None)."""
    name = config.get("active")
    profile = config.get("profiles", {}).get(name)
    return (name, profile) if profile else (None, None)


def mask_key(key: str) -> str:
    """Masque une clé API : on n'affiche que le début et les 4 derniers caractères."""
    if not key:
        return "(manquante)"
    if len(key) <= 10:
        return "****"
    return f"{key[:3]}…{key[-4:]}"


# --- Appels à l'API ----------------------------------------------------------

def http_json(url: str, api_key: str, payload=None, timeout: int = 30) -> dict:
    """Requête HTTP (GET, ou POST si payload) qui renvoie le JSON de la réponse."""
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ask_model(question: str, profile: dict) -> str:
    """Envoie la question au modèle du profil et renvoie la réponse texte."""
    payload = {
        "model": profile["model"],
        "messages": [{"role": "user", "content": question}],
        # Marge large : les modèles "qui réfléchissent" (DeepSeek, Kimi…)
        # consomment des tokens de raisonnement AVANT d'écrire la réponse.
        "max_tokens": 8192,
        # Pas de "temperature" : chaque fournisseur applique sa valeur par défaut.
        # (Les modèles Claude 4.7+ refusent toute temperature < 1 avec une erreur 400.)
    }
    url = profile["base_url"].rstrip("/") + "/chat/completions"
    data = http_json(url, profile["api_key"], payload, timeout=120)

    choice = data["choices"][0]
    content = choice["message"].get("content")
    if not content:
        # Réponse vide : le plus souvent la limite de tokens a été atteinte
        # pendant la phase de raisonnement (finish_reason == "length").
        reason = choice.get("finish_reason")
        raise RuntimeError(
            f"le modèle n'a renvoyé aucun texte (finish_reason={reason}). "
            "Essaie une question plus courte ou un autre profil (?? --select)."
        )
    return content.strip()


def fetch_models(base_url: str, api_key: str) -> list:
    """Renvoie la liste des identifiants de modèles accessibles avec cette clé."""
    data = http_json(base_url.rstrip("/") + "/models", api_key)
    return [m.get("id") for m in data.get("data", []) if m.get("id")]


# --- Commandes ---------------------------------------------------------------

def cmd_show(config: dict) -> int:
    """?? --show : affiche le profil actif et tous les profils configurés."""
    profiles = config.get("profiles", {})
    print(f"Fichier de config : {CONFIG_FILE}")
    if not profiles:
        print("Aucun profil configuré. Ajoutes-en un avec : ?? --add")
        return EXIT_OK
    print(f"Profil actif      : {config.get('active') or '(aucun)'}\n")
    for name, prof in profiles.items():
        marker = "*" if name == config.get("active") else " "
        # .get() : --show doit fonctionner même si un profil est incomplet
        print(f"{marker} {name}")
        print(f"    description : {prof.get('description') or '(manquante)'}")
        print(f"    modèle      : {prof.get('model') or '(manquant)'}")
        print(f"    URL         : {prof.get('base_url') or '(manquante)'}")
        print(f"    clé         : {mask_key(prof.get('api_key', ''))}")
    return EXIT_OK


def choose_from_list(items: list, prompt: str):
    """Affiche une liste numérotée et renvoie l'élément choisi (ou None)."""
    for i, item in enumerate(items, 1):
        print(f"  {i:>3}. {item}")
    answer = ask(prompt, items).strip()
    if answer.isdigit() and 1 <= int(answer) <= len(items):
        return items[int(answer) - 1]
    if answer in items:  # on accepte aussi le nom tapé en entier (ou complété avec Tab)
        return answer
    return None


def choose_model(known: list, base_url: str, api_key: str) -> str:
    """Fait choisir le modèle : liste mémorisée du fournisseur, liste de l'API, ou saisie.

    - known : modèles enregistrés pour ce fournisseur (?? --add-model)
    - Entrée vide : on interroge l'API (/models) pour proposer sa liste
    """
    if known:
        print("Modèles enregistrés pour ce fournisseur :")
        for i, model in enumerate(known, 1):
            print(f"  {i:>3}. {model}")
        prompt = "Numéro, identifiant (Tab pour parcourir), ou Entrée pour la liste de l'API : "
    else:
        prompt = "Identifiant du modèle (Entrée pour choisir dans la liste de l'API) : "
    answer = ask(prompt, known).strip()
    if answer.isdigit() and 1 <= int(answer) <= len(known):
        return known[int(answer) - 1]
    if answer:
        return answer

    try:
        models = fetch_models(base_url, api_key)
    except (urllib.error.URLError, ValueError) as err:
        print(f"Impossible de lister les modèles ({err}).", file=sys.stderr)
        models = []
    model = choose_from_list(models, "Numéro ou nom du modèle (Tab pour parcourir) : ") \
        if models else None
    return model or input("Identifiant du modèle : ").strip()


def remember_model(config: dict, provider: str, model: str) -> bool:
    """Ajoute un modèle à la liste mémorisée d'un fournisseur ; True si nouveau."""
    entry = config["providers"].setdefault(provider, {})
    models = entry.setdefault("models", [])
    if model in models:
        return False
    models.append(model)
    return True


def cmd_add(config: dict) -> int:
    """?? --add : ajoute (ou remplace) un profil = fournisseur + clé + modèle."""
    profiles = config["profiles"]

    # 1. Le fournisseur d'abord : il donne l'URL de l'API et les modèles connus
    provider, info = pick_provider(config, allow_url=True)
    base_url = info["url"]

    # 2. La clé (getpass : rien ne s'affiche, rien ne va dans l'historique)
    api_key = getpass.getpass("Clé API (saisie masquée) : ").strip()
    if not api_key:
        print("Clé vide : profil non créé.", file=sys.stderr)
        return EXIT_NO_KEY

    # 3. Le modèle
    model = choose_model(info["models"], base_url, api_key)
    if not model:
        print("Aucun modèle choisi : profil non créé.", file=sys.stderr)
        return EXIT_USAGE

    # 4. Nom et description, avec des valeurs proposées (Entrée pour accepter)
    # Nom proposé : celui du fournisseur, ou fournisseur-2, -3… s'il est déjà pris
    default_name, n = provider or "", 2
    while default_name in profiles:
        default_name, n = f"{provider}-{n}", n + 1
    name = ask_required("Nom du profil", default_name)
    if not valid_name(name):
        print("Nom invalide : lettres, chiffres, '-', '_' ou '.' uniquement.", file=sys.stderr)
        return EXIT_USAGE
    if name in profiles:
        if input(f"Le profil « {name} » existe déjà. Le remplacer ? [o/N] ").strip().lower() != "o":
            print("Annulé.")
            return EXIT_OK
    description = ask_required("Description", f"{info['label']}, {model.rsplit('/', 1)[-1]}")

    # Le modèle choisi est mémorisé pour ce fournisseur (proposé au prochain --add)
    if provider:
        remember_model(config, provider, model)

    profiles[name] = {"description": description, "base_url": base_url,
                      "model": model, "api_key": api_key}
    if not config.get("active") or input(
            f"Utiliser « {name} » dès maintenant ? [O/n] ").strip().lower() != "n":
        config["active"] = name
    save_config(config)
    print(f"Profil « {name} » enregistré. Profil actif : {config['active']}")
    return EXIT_OK


def cmd_providers(config: dict) -> int:
    """?? --providers : liste les fournisseurs (intégrés + ajoutés) et leurs modèles."""
    custom = config["providers"]
    for name, info in all_providers(config).items():
        origin = "" if name in PROVIDERS else "  [ajouté]"
        print(f"{name:<12} {info['label']:<26} {info['url']}{origin}")
        for model in info["models"]:
            print(f"{'':<15}- {model}")
    if not custom:
        print("\nAjoute un fournisseur : ?? --add-provider   |   un modèle : ?? --add-model")
    return EXIT_OK


def cmd_add_provider(config: dict) -> int:
    """?? --add-provider : ajoute (ou modifie) un fournisseur et ses modèles."""
    providers = all_providers(config)
    name = ask_required("Nom court du fournisseur (ex : moncloud)").lower()
    if not valid_name(name):
        print("Nom invalide : lettres, chiffres, '-', '_' ou '.' uniquement.", file=sys.stderr)
        return EXIT_USAGE
    current = providers.get(name)
    if current and input(f"« {name} » existe déjà ({current['url']}). "
                         "Le modifier ? [o/N] ").strip().lower() != "o":
        print("Annulé.")
        return EXIT_OK

    label = ask_required("Libellé (ex : Mon cloud IA)", current["label"] if current else "")
    while True:
        url = ask_required("URL de l'API compatible OpenAI (ex : https://api.exemple.com/v1)",
                           current["url"] if current else "")
        if valid_url(url):
            break
        print("  URL invalide : elle doit commencer par http:// ou https://")

    entry = config["providers"].setdefault(name, {})
    entry.update({"label": label, "url": url.rstrip("/")})
    entry.setdefault("models", [])

    # Modèles facultatifs, séparés par des virgules
    raw = input("Modèles à mémoriser, séparés par des virgules (facultatif) : ")
    for model in (m.strip() for m in raw.split(",")):
        if model:
            remember_model(config, name, model)

    save_config(config)
    print(f"Fournisseur « {name} » enregistré ({entry['url']}), "
          f"{len(entry['models'])} modèle(s). Utilise-le avec : ?? --add")
    return EXIT_OK


def cmd_add_model(config: dict, wanted) -> int:
    """?? --add-model [fournisseur] : mémorise un modèle pour un fournisseur."""
    provider, info = pick_provider(config, wanted)
    if info["models"]:
        print(f"Modèles déjà enregistrés pour {provider} : {', '.join(info['models'])}")
    model = ask_required(f"Identifiant du modèle à ajouter à « {provider} »")
    if not remember_model(config, provider, model):
        print(f"« {model} » est déjà enregistré pour {provider}.")
        return EXIT_OK
    save_config(config)
    print(f"Modèle « {model} » ajouté à {provider}. Il sera proposé par ?? --add.")
    return EXIT_OK


def pick_profile(config: dict, wanted):
    """Renvoie le nom d'un profil existant, ou None (message d'erreur affiché).

    Si `wanted` est None, affiche la liste numérotée et demande un choix
    (numéro ou nom). Utilisé par --remove, et par --select sans terminal (pipe).
    """
    names = list(config.get("profiles", {}))
    if not names:
        print("Aucun profil configuré. Ajoutes-en un avec : ?? --add", file=sys.stderr)
        return None
    if wanted is None:
        print("Profils disponibles :")
        for i, name in enumerate(names, 1):
            prof = config["profiles"][name]
            marker = "*" if name == config.get("active") else " "
            print(f" {marker}{i:>2}. {name:<15} {prof.get('description') or prof.get('model', '')}")
        wanted = ask("Numéro ou nom du profil (Tab pour parcourir) : ", names).strip()
        if wanted.isdigit() and 1 <= int(wanted) <= len(names):
            wanted = names[int(wanted) - 1]
    if wanted not in names:
        print(f"Profil inconnu : « {wanted} ».", file=sys.stderr)
        return None
    return wanted


def cmd_remove(config: dict, wanted) -> int:
    """?? --remove [nom] : supprime un profil après confirmation."""
    name = pick_profile(config, wanted)
    if name is None:
        return EXIT_USAGE
    if input(f"Supprimer le profil « {name} » et sa clé ? [o/N] ").strip().lower() != "o":
        print("Annulé.")
        return EXIT_OK

    del config["profiles"][name]
    # Si on supprime le profil actif, on bascule sur le premier restant (s'il y en a un)
    if config.get("active") == name:
        config["active"] = next(iter(config["profiles"]), None)
    save_config(config)
    print(f"Profil « {name} » supprimé. Profil actif : {config['active'] or '(aucun)'}")
    return EXIT_OK


def menu(title: str, lines: list, details: list, start: int = 0):
    """Menu interactif dans le terminal ; renvoie l'index choisi, ou None si annulé.

    Touches : Tab / ↓ = suivant, Maj+Tab / ↑ = précédent, 1-9 = aller à la ligne,
    Entrée = valider, Échap / q = annuler. La ligne surlignée est en vidéo inverse ;
    `details[i]` est affiché sous la liste pour la ligne surlignée.
    """
    import termios
    import tty

    fd, out = sys.stdin.fileno(), sys.stdout
    width = shutil.get_terminal_size().columns - 3
    # On coupe les lignes trop longues : une ligne qui déborde casserait le redessin
    lines = [line[:width] for line in lines]
    details = [d[:width] for d in details]
    count, idx = len(lines), start

    def draw(first: bool) -> None:
        if not first:
            out.write(f"\x1b[{count + 1}A")  # remonte au début du menu
        for i, line in enumerate(lines):
            if i == idx:
                out.write(f"\r\x1b[2K\x1b[7m> {line}\x1b[0m\n")  # \x1b[7m = vidéo inverse
            else:
                out.write(f"\r\x1b[2K  {line}\n")
        out.write(f"\r\x1b[2K  \x1b[2m{details[idx]}\x1b[0m\n")  # \x1b[2m = texte atténué
        out.flush()

    print(f"{title}\n(Tab/↓ : suivant · Maj+Tab/↑ : précédent · Entrée : activer · Échap/q : annuler)")
    old = termios.tcgetattr(fd)
    out.write("\x1b[?25l")  # cache le curseur pendant la navigation
    try:
        tty.setcbreak(fd)  # touches lues une par une, sans écho ; Ctrl-C reste actif
        draw(True)
        while True:
            key = os.read(fd, 1)
            if key in (b"\r", b"\n"):
                return idx
            if key in (b"q", b"Q"):
                return None
            if key == b"\t":
                idx = (idx + 1) % count
            elif key.isdigit() and 1 <= int(key) <= count:
                idx = int(key) - 1
            elif key == b"\x1b":
                # Séquence d'échappement (flèches, Maj+Tab) ou Échap seul
                seq = b""
                while select.select([fd], [], [], 0.05)[0]:
                    seq += os.read(fd, 1)
                if not seq:
                    return None                      # Échap seul : annuler
                if seq in (b"[Z", b"[A", b"OA"):     # Maj+Tab, flèche haut
                    idx = (idx - 1) % count
                elif seq in (b"[B", b"OB"):          # flèche bas
                    idx = (idx + 1) % count
            draw(False)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        out.write("\x1b[?25h")  # réaffiche le curseur
        out.flush()


def cmd_select(config: dict) -> int:
    """?? --select : menu des clés installées (Tab pour naviguer), active celle choisie."""
    profiles = config["profiles"]
    if not profiles:
        print("Aucune clé installée. Ajoutes-en une avec : ?? --add", file=sys.stderr)
        return EXIT_NO_KEY
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        # Pas de terminal (pipe) : pas de menu possible, liste numérotée à la place
        return activate(config, pick_profile(config, None))

    names = list(profiles)
    active = config.get("active")
    # ● en tête de ligne = profil actif (en début de ligne pour ne pas être coupé)
    lines = [f"{'●' if name == active else ' '} {name:<14} {p['description']:<42} {p['model']}"
             for name, p in profiles.items()]
    details = [f"URL : {p['base_url']}   clé : {mask_key(p['api_key'])}" for p in profiles.values()]
    start = names.index(active) if active in names else 0

    idx = menu("Clés installées :", lines, details, start)
    if idx is None:
        print("Annulé : profil actif inchangé.")
        return EXIT_OK
    return activate(config, names[idx])


def activate(config: dict, wanted) -> int:
    """Rend le profil `wanted` actif et l'enregistre (None : choix annulé ou invalide)."""
    if wanted is None:
        return EXIT_USAGE
    config["active"] = wanted
    save_config(config)
    print(f"Profil actif : {wanted} ({config['profiles'][wanted]['model']})")
    return EXIT_OK


def cmd_models(config: dict) -> int:
    """?? --models : liste les modèles accessibles avec le profil actif."""
    name, profile = active_profile(config)
    if not profile:
        print("Aucun profil actif. Lance : ?? --add", file=sys.stderr)
        return EXIT_NO_KEY
    for model in fetch_models(profile["base_url"], profile["api_key"]):
        print(model)
    return EXIT_OK


def cmd_ask(config: dict, raw: str) -> int:
    """Usage normal : ?? <question>."""
    question = raw.strip()
    if question.startswith(PREFIX):
        question = question[len(PREFIX):].strip()
    if not question:
        print("Usage : ?? <ta question>   (ou ?? --help)", file=sys.stderr)
        return EXIT_USAGE

    name, profile = active_profile(config)
    if not profile:
        print("Aucun profil actif. Ajoutes-en un avec : ?? --add", file=sys.stderr)
        return EXIT_NO_KEY
    try:
        print(ask_model(question, profile))
    except (RuntimeError, KeyError, IndexError) as err:
        print(f"Erreur ({name}) : {err}", file=sys.stderr)
        return EXIT_EMPTY
    return EXIT_OK


# --- Point d'entrée ----------------------------------------------------------

def main() -> int:
    args = sys.argv[1:]
    command = args[0] if args else ""

    if command in ("--help", "-h"):
        print(__doc__.strip())
        return EXIT_OK

    try:
        config = load_config()
        if command == "--show":
            return cmd_show(config)
        if command == "--providers":
            return cmd_providers(config)
        if command == "--add-provider":
            return cmd_add_provider(config)
        # Un fournisseur ajouté à la main avec une URL fausse bloquerait --add
        if not check_providers(config):
            return EXIT_USAGE
        if command == "--add-model":
            return cmd_add_model(config, args[1] if len(args) > 1 else None)
        if command == "--add":
            return cmd_add(config)
        if command == "--remove":
            return cmd_remove(config, args[1] if len(args) > 1 else None)

        # --show, --add et --remove marchent même avec un profil incomplet (pour
        # pouvoir le voir, le recréer ou le supprimer) ; le reste exige des profils complets.
        if not check_profiles(config):
            return EXIT_NO_KEY
        if command == "--select":
            return cmd_select(config)
        if command == "--models":
            return cmd_models(config)

        # Option inconnue (faute de frappe, ancienne commande comme --choose) :
        # on ne l'envoie surtout pas au modèle comme si c'était une question
        if command.startswith("--"):
            print(f"Option inconnue : {command}   (voir ?? --help)", file=sys.stderr)
            return EXIT_USAGE

        # La question vient des arguments, sinon de l'entrée standard (pipe)
        if args:
            raw = " ".join(args)
        elif not sys.stdin.isatty():
            raw = sys.stdin.read()
        else:
            raw = ""
        return cmd_ask(config, raw)

    except urllib.error.HTTPError as err:
        # Affiche le message d'erreur de l'API (clé invalide, modèle inconnu…)
        body = err.read().decode("utf-8", errors="replace")
        print(f"Erreur HTTP {err.code} : {body}", file=sys.stderr)
        return EXIT_HTTP
    except urllib.error.URLError as err:
        print(f"Erreur réseau : {err.reason}", file=sys.stderr)
        return EXIT_NETWORK
    except (yaml.YAMLError, json.JSONDecodeError, ValueError) as err:
        # Fichier de profils mal formé (souvent : indentation YAML après une édition à la main)
        print(f"Erreur de lecture des profils : {err}", file=sys.stderr)
        return EXIT_USAGE
    except (KeyboardInterrupt, EOFError):
        print("\nAnnulé.", file=sys.stderr)
        return EXIT_CANCEL


if __name__ == "__main__":
    sys.exit(main())
