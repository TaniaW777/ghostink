<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="Logo de Ghostink" width="160">
  </picture>
</p>

<h1 align="center">Ghostink</h1>

<p align="center">
  <em>Un détecteur neuronal de texte généré par IA, construit de zéro, et un regard honnête sur les raisons pour lesquelles ce problème est si difficile.</em>
</p>

<p align="center">
  <a href="https://taniaw777.github.io/ghostink/"><img src="https://img.shields.io/badge/live%20demo-GitHub%20Pages-blueviolet" alt="Démo en ligne"></a>
  <a href="https://github.com/TaniaW777/ghostink/actions/workflows/ci.yml"><img src="https://github.com/TaniaW777/ghostink/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.13-blue" alt="Python 3.13">
  <img src="https://img.shields.io/badge/TensorFlow-2.21-orange" alt="TensorFlow 2.21">
  <img src="https://img.shields.io/badge/pre--trained%20models-none-success" alt="Aucun modèle pré-entraîné">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="Licence MIT"></a>
</p>

<p align="center">
  <a href="https://taniaw777.github.io/ghostink/">Démo en ligne</a> ·
  <a href="#pourquoi-ghostink">Pourquoi</a> ·
  <a href="#fonctionnement">Fonctionnement</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#pile-technique-et-choix">Pile technique</a> ·
  <a href="#résultats">Résultats</a> ·
  <a href="#données-et-confidentialité">Confidentialité</a> ·
  <a href="#démarrer">Démarrer</a>
</p>

<p align="center"><a href="README.md">English version</a></p>

## En bref

| | |
|---|---|
| **Problème** | Distinguer un texte écrit par un humain d'un texte généré par une IA. |
| **Approche** | Un réseau de neurones entraîné de zéro avec TensorFlow/Keras, sans aucun modèle pré-entraîné. |
| **Données** | 81,154 textes issus de 2 jeux de données publics de Hugging Face. |
| **Modèle** | 160,017 paramètres. |
| **Résultat clé** | Sur le test v2, 82.8 % des textes reçoivent un verdict ; sur ceux-là, le taux de faux positifs humains est de 1.4 % et l'accuracy de 98.4 %. |
| **Constat honnête** | Entraîné sur un jeu de données et testé sur l'autre, la ROC-AUC tombe à 0.638 (*recent* → *abstracts*) et 0.473 (*abstracts* → *recent*), proche du hasard : la preuve d'un *shortcut learning* (apprentissage par raccourcis). |
| **Démo en ligne** | [taniaw777.github.io/ghostink](https://taniaw777.github.io/ghostink/), fonctionne dans votre navigateur. |
| **Essayer** | `python app/app.py` |

## Démo

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="reports/figures/app_screenshot_dark.png">
    <img src="reports/figures/app_screenshot.png" alt="Capture d'écran de l'application Ghostink" width="800">
  </picture>
</p>

<p align="center"><img src="reports/figures/app_screenshot_mobile.png" alt="Capture d'écran de l'application Ghostink sur téléphone" width="260"></p>

L'application web Ghostink : collez un texte, obtenez un verdict, la probabilité qu'il ait été écrit par une IA et les mots qui ont le plus pesé.

Pour régénérer les captures : `python scripts/take_screenshots.py`

## Démo en ligne

<p align="center"><a href="https://taniaw777.github.io/ghostink/"><img src="reports/figures/web_demo.png" alt="Capture d'écran de la démo Ghostink dans le navigateur" width="800"></a></p>

<p align="center"><img src="reports/figures/web_demo_mobile.png" alt="Capture d'écran de la démo Ghostink dans le navigateur, sur téléphone" width="260"></p>

**[Ouvrir la démo en ligne](https://taniaw777.github.io/ghostink/)**

La démo en ligne utilise le même modèle v2 que l'application Python, exporté depuis Keras dans un seul fichier JSON (`web/data/model.json`). Son inférence est réécrite à la main en JavaScript pur (`web/ghostink.js`), sans bibliothèque de ML. Il n'y a aucun serveur : le texte est analysé sur votre appareil et ne le quitte jamais.

**Parité avec Keras.** Sur les fixtures de parité (textes du test v2, exemples de l'application et cas limites écrits pour piéger la normalisation), JavaScript donne les mêmes identifiants de mots, le même nombre de mots et le même verdict que Keras pour 308 fixtures sur 308, avec un écart maximal de P(AI) de 1.192e-7 (tolérance 1e-5). Sur tout le jeu de test v2 (10,198 textes), 0 verdict diffère et l'écart maximal de P(AI) est de 1.192e-7.

Source : `node web/tests/parity.mjs` pour les fixtures ; une vérification ponctuelle sur tout le jeu de test, non commitée.

## Pourquoi Ghostink

Les textes générés par IA sont partout : dans les devoirs, les candidatures, les articles et les réseaux sociaux. Les enseignants veulent protéger l'intégrité académique, et les lecteurs veulent savoir quand une désinformation est produite en masse par une machine.

Les outils existants ne suffisent pas. OpenAI a retiré son propre classifieur en juillet 2023 pour faible précision ([OpenAI](https://openai.com/index/new-ai-classifier-for-indicating-ai-written-text)). Sept détecteurs populaires ont signalé en moyenne 61.3 % des rédactions TOEFL de non-natifs comme générées par IA ([Liang et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10382961/)). Les détecteurs résistent mal aux attaques et aux domaines nouveaux ([RAID](https://arxiv.org/abs/2405.07940)). Enfin, un watermark n'est lisible que par l'éditeur de l'IA qui l'a posé.

L'objectif de Ghostink : construire un détecteur transparent, de zéro, et mesurer honnêtement ses limites.

**Ce que j'ai construit.** Le point de départ était un notebook de cours (analyse de sentiment IMDB) ; tout le reste a été conçu et réalisé dans ce projet : l'adaptation à la détection, le diagnostic des raccourcis, la normalisation, le découpage sans fuite, les seuils calibrés, l'API, l'interface, les tests et la CI.

## Ce que fait Ghostink

- Donne l'un des 4 verdicts : **Human** (humain), **AI** (IA), **Uncertain** (incertain) ou **Not enough text** (texte trop court).
- Indique la probabilité P(AI) que le texte ait été généré par une IA.
- Surligne les mots qui ont poussé le verdict vers Human ou vers AI.
- Fonctionne dans une interface web construite avec Gradio.
- Guide l'analyse dans l'application : un compteur de mots, des exemples prêts à l'emploi et un verdict expliqué en langage clair.
- Propose une interface en ligne de commande et une API Python (`Detector`).
- Produit des rapports reproductibles : métriques, figures et tableaux Markdown générés par le code.

## Exemple de sortie

La sortie réelle de l'interface en ligne de commande sur le texte d'exemple généré par IA de l'application (`app/examples.json`) :

```powershell
python -m human_or_ai.predict "Sure! Creating a new programming language is a big project ... Let me know if you have any other questions."
```

```json
{
  "p_ai": 0.9962310791015625,
  "verdict": "AI",
  "n_words": 231,
  "signals": [
    [
      "here",
      -85.18904113769531
    ],
    [
      "i",
      -82.15825653076172
    ],
    [
      "helps",
      75.37252807617188
    ],
    [
      "involves",
      69.94418334960938
    ],
    [
      "questions",
      66.63217163085938
    ],
    [
      "sure",
      62.76293182373047
    ],
    [
      "might",
      60.536861419677734
    ],
    [
      "understand",
      60.271080017089844
    ],
    [
      "let",
      58.383731842041016
    ],
    [
      "include",
      57.25343322753906
    ]
  ]
}
```

## Fonctionnement

**Architecture du modèle**

```mermaid
flowchart TB
  I["Raw text"] --> NT["normalize_text()<br/>remove formatting artifacts"]
  NT --> TV["TextVectorization<br/>10,000-word vocabulary · 250 tokens"]
  TV --> EM["Embedding · 16 dims · mask_zero"]
  EM --> D1["Dropout 0.2"] --> GAP["GlobalAveragePooling1D"] --> D2["Dropout 0.2"]
  D2 --> OUT["Dense(1, sigmoid)<br/>P(AI)"]
```

**Décision**

```mermaid
flowchart TD
  S["Input text"] --> W{"At least 50 words?"}
  W -- no --> NE["Not enough text"]
  W -- yes --> P["P(AI) from the model"]
  P --> H{"P(AI) ≤ 0.2396?"}
  H -- yes --> HU["Human"]
  H -- no --> A{"P(AI) ≥ 0.8133?"}
  A -- yes --> AI["AI"]
  A -- no --> U["Uncertain"]
```

Le modèle transforme un texte en un seul nombre, P(AI), la probabilité qu'il ait été généré par une IA. Deux seuils transforment ce nombre en verdict. Ils sont choisis sur la validation, jamais sur le test, pour qu'au plus 2 % des textes humains soient accusés à tort et qu'au plus 2 % des textes IA soient manqués. Entre les deux seuils, le verdict est *Uncertain*. Cette zone existe volontairement : quand le modèle n'est pas sûr, mieux vaut s'abstenir que d'accuser un humain à tort. Les textes de moins de 50 mots sont refusés, car le modèle est beaucoup moins fiable sur eux.

## Architecture

**Vue d'ensemble du système**

```mermaid
flowchart LR
  subgraph DATA["Public datasets · downloaded at runtime, never committed"]
    HF1[("silentone0725/<br/>ai-human-text-detection-v1")]
    HF2[("Ateeqq/<br/>AI-and-Human-Generated-Text")]
  end
  subgraph PIPE["Training & evaluation · src/human_or_ai"]
    D["data.py<br/>load · merge · leak-free split"] --> N["normalize.py<br/>remove format artifacts"]
    N --> T["train.py<br/>TensorFlow / Keras"]
    T --> E["evaluate.py · diagnose.py<br/>metrics · calibration · shortcuts"]
    E --> C["decision_report.py<br/>thresholds"]
  end
  subgraph ART["artifacts/v2 · versioned"]
    M["model.keras"]
    K["calibration.json"]
  end
  subgraph SERVE["Inference"]
    P["predict.py<br/>Detector API · CLI"]
    A["app/app.py<br/>Gradio UI"]
  end
  HF1 --> D
  HF2 --> D
  T --> M
  C --> K
  M --> P
  K --> P
  P --> A
  E --> R["reports/<br/>JSON · figures · Markdown"]
```

**Requête de prédiction**

```mermaid
sequenceDiagram
  actor U as User
  participant G as Gradio app
  participant D as Detector (predict.py)
  participant M as Keras model
  U->>G: Paste a text
  G->>D: predict([text])
  D->>D: normalize_text · count words
  D->>M: TextVectorization + forward pass
  M-->>D: P(AI)
  D-->>G: Verdict · probability · word signals
  G-->>U: Result card
  Note over G,D: The text stays in memory: nothing is written to disk, logged or sent elsewhere.
```

**Historique des expériences**

```mermaid
flowchart LR
  V1["v1 · course notebook<br/>test accuracy 96.0%"] --> DG["Diagnosis<br/>cross-dataset AUC 0.648 / 0.468<br/>format shortcuts up to AUC 0.79"]
  DG --> V2["v2 · normalized, leak-free data<br/>format shortcuts AUC 0.50"]
  V2 --> TH["Calibrated thresholds<br/>Human / Uncertain / AI"]
  TH --> APP["App · CLI · CI"]
```

**Démo dans le navigateur**

```mermaid
flowchart LR
  subgraph PY["Python · offline"]
    K["artifacts/v2<br/>model.keras · calibration.json"] --> X["scripts/export_web_model.py"]
    X --> J["web/data/model.json<br/>vocabulary · weights · thresholds"]
    K --> F["scripts/make_parity_fixtures.py"]
    F --> T["web/tests/fixtures.json"]
  end
  subgraph BR["Browser · GitHub Pages"]
    J --> G["ghostink.js<br/>normalize · tokenize · average · sigmoid · decide"]
    G --> U["index.html<br/>result card · gauge · word signals"]
  end
  T --> P["parity.mjs<br/>JavaScript = Keras within 1e-5"]
  G --> P
```

**Structure du dépôt**

```text
ghostink/
├── .github/
│   └── workflows/          # CI : lint et tests à chaque push
├── app/
│   ├── app.py              # interface web Gradio
│   └── examples.json       # textes d'exemple affichés dans l'application
├── artifacts/
│   └── v2/                 # modèle final (model.keras) et seuils (calibration.json)
├── assets/                 # logos, favicon et image d'aperçu pour les réseaux
├── configs/
│   ├── default.yaml        # expérience v1
│   └── v2.yaml             # expérience v2 : normalisation, split sans fuite, cibles de décision
├── eval/
│   └── real_world/         # jeu de test « vraie vie » fait main (format et CSV vide)
├── notebooks/              # notebook du cours d'origine et analyse des erreurs
├── reports/
│   ├── diagnosis/          # diagnostics JSON par version (v1, v2)
│   ├── figures/            # matrices de confusion, diagrammes de fiabilité, graphiques de mots
│   └── *.md, *.json        # comparaison, rapport de décision, diagnostic, métriques
├── src/
│   └── human_or_ai/        # données, normalisation, entraînement, évaluation, calibration, prédiction
├── tests/                  # tests unitaires pytest
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── README.fr.md
├── pyproject.toml
└── requirements.txt
```

## Pile technique et choix

| Technologie | Rôle | Pourquoi ce choix |
|---|---|---|
| Python 3.13 | Langage | Langage standard de l'écosystème ML. |
| TensorFlow 2.21 / Keras 3 | Construction et entraînement du modèle | Construire et entraîner le réseau de zéro. `TextVectorization` est enregistrée dans le modèle : entraînement et inférence utilisent exactement le même prétraitement, dans un seul fichier `.keras`. |
| NumPy · pandas | Données | Traitement tabulaire efficace de dizaines de milliers de textes. |
| scikit-learn | Splits et métriques | `GroupShuffleSplit` pour le split sans fuite par titre ; métriques éprouvées (ROC-AUC, matrice de confusion). |
| Hugging Face `datasets` | Accès aux données | Charge les jeux publics par identifiant, sans les redistribuer dans ce dépôt. |
| PyYAML | Configuration | v1 et v2 ne diffèrent que par leur fichier YAML. |
| Gradio 6.31 | Interface web | Une interface ML propre et accessible en Python pur, déployable sur Hugging Face Spaces. |
| JavaScript pur + GitHub Pages | Démo dans le navigateur | Un hébergement gratuit et immédiat, sans serveur : l'inférence tourne sur l'appareil de l'utilisateur, donc le texte n'est jamais transmis. Sans framework ni bibliothèque de ML, la page reste légère et facile à auditer. |
| Matplotlib | Figures | Diagrammes de fiabilité, matrices de confusion et graphiques d'influence des mots dans `reports/`. |
| pytest · ruff | Qualité | Tests unitaires (normalisation, splits, seuils, prédiction) et lint rapide. |
| GitHub Actions | CI | Lint et tests à chaque push, sans entraînement ni téléchargement de données. |

**Volontairement absents.** Aucun transformer ni modèle de langage pré-entraîné : c'est un projet d'apprentissage construit de zéro, l'influence de chaque mot reste lisible, l'entraînement prend quelques minutes sur CPU, et le projet ne dépend d'aucun modèle externe dont on ne contrôle pas les données.

## Données et confidentialité

### Pourquoi les données d'entraînement ne sont pas dans ce dépôt

1. **Les licences.** Les deux jeux de données appartiennent à des tiers et ont leurs propres licences (CC BY 4.0 avec attribution, et MIT). On les cite et on les charge depuis leur source, au lieu de les redistribuer.
2. **La reproductibilité.** Les identifiants des jeux de données sont fixés dans les fichiers de configuration et la version de `datasets` est fixée dans `requirements.txt` : chacun charge les mêmes jeux de la même façon.
3. **La taille.** Des dizaines de milliers de textes alourdiraient l'historique Git pour rien.
4. **Une seule source de vérité.** Les corrections faites en amont par les auteurs des jeux profitent à tout le monde.
5. **Un dépôt propre.** Le cache local de Hugging Face reste en dehors du dépôt, et `.gitignore` exclut les données téléchargées.

Ce qui **est** versionné : le code, les configurations, les rapports de métriques et le petit modèle final (`artifacts/v2`, environ 2.07 Mo), pour que l'application fonctionne juste après un clone.

### Votre texte n'est jamais enregistré

- Le texte soumis est traité en mémoire, par le modèle chargé au démarrage.
- L'application n'écrit rien sur le disque et n'enregistre pas le texte dans un log. La seule sortie de l'interface en ligne de commande est le résultat JSON, affiché dans votre propre terminal.
- L'application n'a pas de fonction de *flagging* : aucun texte ne peut être sauvegardé depuis l'interface.
- Le code de prédiction ne fait aucun appel réseau.
- Les statistiques d'usage de Gradio sont désactivées (`analytics_enabled=False`).

**Dans la démo en ligne**, le texte est analysé par JavaScript sur votre appareil et n'est jamais envoyé nulle part. La page ne fait aucune requête hors de son propre site (aucun CDN, aucune police distante, aucune statistique, aucun traceur), et une politique de sécurité du contenu (CSP) stricte, dans `web/index.html`, limite chaque ressource au site lui-même : `default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'`. La page n'enregistre rien : ni `localStorage`, ni `sessionStorage`, ni IndexedDB, ni cookie.

Privacy by design : la donnée la plus sûre est celle qu'on ne garde jamais.

## Résultats

**Évaluations par version.** Métriques au seuil de décision par défaut du modèle, comme décrit dans le rapport source. v1 est le modèle d'origine du notebook, sur le texte brut ; v2 est la même architecture sur des données normalisées, dédoublonnées et sans fuite. Lignes croisées (*cross*) : modèle réentraîné sur un seul jeu de données, testé sur le split de test de l'autre jeu. Le tableau est reproduit tel quel (en anglais).

| Evaluation | Version | Accuracy | FPR human ↓ | TPR AI ↑ | ROC-AUC | ECE ↓ | Texts |
|---|---|---:|---:|---:|---:|---:|---:|
| test (in-distribution) | v1 | 96.0% | 5.3% | 97.6% | 0.990 | 0.018 | 9,758 |
| test (in-distribution) | v2 | 95.4% | 5.2% | 96.0% | 0.988 | 0.010 | 10,198 |
| cross: recent → abstracts | v1 | 53.9% | 10.4% | 18.3% | 0.648 | 0.341 | 5,727 |
| cross: recent → abstracts | v2 | 52.1% | 7.0% | 11.3% | 0.638 | 0.384 | 5,727 |
| cross: abstracts → recent | v1 | 59.7% | 3.7% | 0.8% | 0.468 | 0.389 | 4,031 |
| cross: abstracts → recent | v2 | 57.6% | 4.0% | 0.7% | 0.473 | 0.412 | 4,471 |
| test, texts < 50 words | v1 | 87.7% | 12.5% | 90.9% | 0.954 | 0.119 | 861 |
| test, texts < 50 words | v2 | 87.0% | 12.9% | 85.0% | 0.947 | 0.121 | 1,031 |

Source : [`reports/comparison_v1_v2.md`](reports/comparison_v1_v2.md) — à régénérer avec `python -m human_or_ai.compare --versions v1 v2`

**Verdicts avec les seuils de décision de v2.** Couverture (*coverage*) = part des textes qui reçoivent un verdict Human ou AI. Le FPR, le FNR et l'accuracy sont calculés sur les textes décidés uniquement.

| evaluation | n | coverage | uncertain | not enough text | FPR (decided) | FNR (decided) | accuracy (decided) |
|---|---|---|---|---|---|---|---|
| test v2 | 10198 | 82.8% | 7.1% | 10.1% | 1.4% | 1.8% | 98.4% |

Source : [`reports/decision_v2.md`](reports/decision_v2.md) — à régénérer avec `python -m human_or_ai.decision_report --config configs/v2.yaml`

**Ce que disent ces chiffres.** Sur son propre test, v2 atteint 95.4 % d'accuracy et une ROC-AUC de 0.988, mais v1 et v2 ne sont pas testés sur les mêmes textes (9,758 contre 10,198) : ce n'est pas une comparaison à l'identique. La normalisation améliore la calibration : l'erreur de calibration attendue (ECE) passe de 0.018 à 0.010, avec un taux de faux positifs humains presque inchangé (5.3 % → 5.2 %). Elle ne règle pas la généralisation : entraîné sur un jeu de données et testé sur l'autre, v2 reste proche du hasard, avec une ROC-AUC de 0.638 et 0.473. Les textes courts restent un point faible : sous 50 mots, 12.9 % des textes humains sont signalés comme IA, c'est pourquoi l'application les refuse. Avec les seuils, le taux de faux positifs sur les textes décidés tombe à 1.4 %, mais seuls 82.8 % des textes du test reçoivent un verdict : 7.1 % sont *Uncertain* et 10.1 % sont trop courts.

**Glossaire des métriques.**

- **FPR** (taux de faux positifs) : la part de textes humains classés IA à tort.
- **TPR** (taux de vrais positifs) : la part de textes IA bien détectés.
- **FNR** (taux de faux négatifs) : la part de textes IA manqués.
- **AUC** (aire sous la courbe ROC) : la capacité à classer un texte IA au-dessus d'un texte humain, de 0.5 (hasard) à 1 (parfait).
- **ECE** (erreur de calibration attendue) : l'écart moyen entre la confiance du modèle et sa précision réelle.
- **Coverage** (couverture) : la part de textes qui reçoivent un verdict.

## Ce que j'ai découvert : l'apprentissage par raccourcis

Le premier modèle (v1) obtenait **96.0 %** d'accuracy sur son test. Ce chiffre semblait excellent, et il était trompeur. Le diagnostic complet est dans [`reports/diagnosis.md`](reports/diagnosis.md).

**Il reconnaissait des sources, pas l'écriture d'une IA.** D'un jeu de données à l'autre, sa ROC-AUC tombait à 0.648 et 0.468, proche d'un pile ou face.

**L'artefact `do n't`.** Les textes humains de *recent* viennent de corpus tokenisés où les contractions sont séparées (`do n't`). Dans le train v1, 21.0 % des textes humains contenaient un `n't` séparé, contre 0.0 % des textes IA ; une contraction normale (`don't`) apparaissait dans 5.2 % des textes humains et 37.3 % des textes IA. `nt`, `s` et `re` étaient les 3 premiers mots « humains » du modèle, et `cant` figurait parmi ses mots « IA » les plus forts. **Écrire `can't` correctement poussait vers l'IA.**

**Les sauts de ligne des résumés IA.** Dans *abstracts*, 100 % des résumés IA contenaient un saut de ligne, contre 0 % des résumés humains. Sur tout le train v1 : 58.4 % des textes IA contre 0.7 % des textes humains, et ce seul indice atteignait une AUC de 0.79.

**La fuite de validation par les titres.** Dans v1, 3,738 résumés de validation sur 4,581 (82 %) avaient leur titre dans le train. v2 découpe ce jeu par titre.

**Après normalisation (v2).** `normalize_text` est appliquée aux deux classes. Dans le train v2 ([`reports/shortcuts_v2.json`](reports/shortcuts_v2.json)), le plus fort des 6 motifs de format a une AUC de 0.50 : aucun ne sépare plus les classes à lui seul. Mais cela **ne règle pas** la généralisation entre jeux de données : la ROC-AUC croisée de v2 reste à 0.638 et 0.473.

## Pratiques d'ingénierie

- **Reproductibilité** : graine fixée (42) et opérations TensorFlow déterministes (`enable_op_determinism`) ; deux entraînements donnent des résultats identiques.
- **Expériences pilotées par la configuration** : `configs/default.yaml` et `configs/v2.yaml`.
- **Chiffres générés par le code** (`compare.py`, `decision_report.py`), pas écrits à la main.
- **30 tests unitaires** (`pytest`), sans téléchargement ni entraînement.
- **CI** : GitHub Actions lance `ruff check .` et `pytest -q` à chaque push.
- **Historique** au format Conventional Commits (`feat:`, `fix:`, `docs:`…).
- **Compatibilité Windows** : vocabulaire enregistré dans la config JSON UTF-8 du modèle, fins de ligne LF imposées par `.gitattributes`.

## Limites

- **Anglais uniquement.**
- **Deux sources de données seulement.** Le modèle a vu deux jeux de données, pas la variété des textes réels.
- **Les textes de moins de 50 mots sont refusés** (*Not enough text*) : sur eux, 12.9 % des textes humains sont signalés comme IA.
- **Faible généralisation entre jeux de données** : entraîné sur un jeu et testé sur l'autre, la ROC-AUC est de 0.638 (*recent* → *abstracts*) et 0.473 (*abstracts* → *recent*).
- **Non testé sur des textes IA paraphrasés**, ni sur des textes de modèles d'IA absents des données d'entraînement.
- **Le taux de faux positifs n'est pas nul** : sur les textes du test décidés, il est de 1.4 % ; l'outil peut donc accuser un humain.
- **Biais probable contre les personnes qui écrivent en anglais sans être natives**, signalé pour les détecteurs d'IA en général par Liang et al. (2023). Il n'a pas été mesuré pour ce modèle.
- **Le modèle ignore l'ordre des mots** : la moyenne des embeddings transforme chaque texte en sac de mots.
- **Le jeu de test « vraie vie » n'est pas encore rempli** : `eval/real_world/real_world.csv` ne contient que son en-tête.
- Les lecteurs d'écran peuvent annoncer deux fois le libellé du bouton Analyze (une limite de Gradio).

## Éthique

Ghostink est un outil d'alerte, jamais une preuve. Il ne doit jamais servir à accuser ni à sanctionner qui que ce soit. Un faux positif peut faire un tort réel à un étudiant ou à un auteur qui n'a rien fait de mal, et il a été signalé que les détecteurs visent plus souvent les personnes qui écrivent en anglais sans être natives. Si un texte fait naître un doute, la bonne étape suivante est une conversation avec son auteur, pas une sanction.

## Questions ouvertes

Si les entreprises qui construisent ces modèles ne savent pas détecter de façon fiable leurs propres productions (OpenAI a retiré son classifieur de texte IA en juillet 2023 à cause de sa faible précision : il détectait 26 % des textes IA et signalait 9 % des textes humains), sur quelle base accuse-t-on des étudiants et des auteurs d'avoir utilisé l'IA ?

Des textes écrits bien avant l'existence de l'IA sont parfois étiquetés comme générés : lors d'un test, ZeroGPT a estimé le préambule de la Déclaration d'indépendance de 1776 généré par IA à 97.93 %. Les détecteurs mesurent-ils le style d'une machine, ou simplement une écriture formelle, régulière et sans faute ?

Sept détecteurs populaires ont signalé en moyenne 61.3 % des essais écrits par des personnes non anglophones natives comme générés par IA (Liang et al., 2023). Qui porte la responsabilité d'un faux positif : l'outil, l'institution qui l'utilise, ou personne ?

Les modèles de langage apprennent à écrire à partir de textes humains. À mesure qu'ils progressent, existe-t-il encore une frontière stable entre le style « humain » et le style « machine », ou la détection devra-t-elle passer du texte lui-même à sa provenance (watermarks, traces du processus d'écriture) ?

Sources :
[OpenAI](https://openai.com/index/new-ai-classifier-for-indicating-ai-written-text) ·
[Decrypt](https://decrypt.co/286121/ai-detectors-fail-reliability-risks) ·
[Liang et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10382961/) ·
[arXiv:2405.07940](https://arxiv.org/abs/2405.07940)

## Feuille de route

- [ ] Une **branche n-grammes** (TF-IDF), entraînée de zéro.
- [ ] Une **branche stylométrique** (longueur des phrases, ponctuation, richesse du vocabulaire).
- [ ] Un modèle **Conv1D ou LSTM** entraîné de zéro, pour exploiter l'ordre des mots.
- [ ] Une **calibration par température** de la probabilité de sortie.
- [ ] Des **seuils croisés entre jeux de données** : vérifier si des seuils calibrés sur un jeu se transfèrent à un autre.
- [ ] Un **jeu de test « vraie vie »** (`eval/real_world/`), avec des textes différents des données d'entraînement.
- [ ] Une détection **multilingue**, dont le français et des langues africaines.
- [ ] Un **déploiement** sur Hugging Face Spaces.

## Démarrer

Tout tourne sur CPU. Le modèle v2 entraîné est inclus : la prédiction et l'application fonctionnent dès l'installation. Le réentraînement télécharge les deux jeux de données depuis Hugging Face à la première exécution.

**Nommage.** Ghostink est le nom du projet ; le paquet Python s'appelle `human_or_ai` ; le dépôt est `TaniaW777/ghostink`.

**Windows (PowerShell)**

```powershell
# 1. Cloner
git clone https://github.com/TaniaW777/ghostink.git
cd ghostink

# 2. Créer et activer un environnement virtuel
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Installer
pip install -r requirements.txt
pip install -e .

# 4. Analyser un texte en ligne de commande
python -m human_or_ai.predict "votre texte ici"

# 5. Lancer l'application
python app/app.py

# 6. Réentraîner v2 et le diagnostiquer
python -m human_or_ai.train --version v2 --config configs/v2.yaml
python -m human_or_ai.diagnose --version v2 --config configs/v2.yaml

# 7. Régénérer les rapports (seuils de décision et comparaison v1/v2)
python -m human_or_ai.decision_report --config configs/v2.yaml
python -m human_or_ai.compare --versions v1 v2

# 8. Lancer les tests
pytest

# 9. Prévisualiser la démo dans le navigateur, en local sur http://127.0.0.1:8000
python scripts/serve_web.py

# 10. Régénérer le modèle du navigateur et vérifier la parité avec Keras (Node.js nécessaire)
python scripts/export_web_model.py
python scripts/make_parity_fixtures.py
node web/tests/parity.mjs
```

**macOS / Linux (bash)**

```bash
# 1. Cloner
git clone https://github.com/TaniaW777/ghostink.git
cd ghostink

# 2. Créer et activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate

# 3. Installer
pip install -r requirements.txt
pip install -e .

# 4. Analyser un texte en ligne de commande
python -m human_or_ai.predict "votre texte ici"

# 5. Lancer l'application
python app/app.py

# 6. Réentraîner v2 et le diagnostiquer
python -m human_or_ai.train --version v2 --config configs/v2.yaml
python -m human_or_ai.diagnose --version v2 --config configs/v2.yaml

# 7. Régénérer les rapports (seuils de décision et comparaison v1/v2)
python -m human_or_ai.decision_report --config configs/v2.yaml
python -m human_or_ai.compare --versions v1 v2

# 8. Lancer les tests
pytest

# 9. Prévisualiser la démo dans le navigateur, en local sur http://127.0.0.1:8000
python scripts/serve_web.py

# 10. Régénérer le modèle du navigateur et vérifier la parité avec Keras (Node.js nécessaire)
python scripts/export_web_model.py
python scripts/make_parity_fixtures.py
node web/tests/parity.mjs
```

Pour reproduire aussi la référence v1 : `python -m human_or_ai.train --version v1` puis `python -m human_or_ai.diagnose --version v1`.

## Contribuer

Les idées, les signalements de bugs, de meilleurs tests, de nouveaux textes pour le jeu « vraie vie » et les pull requests sont tous les bienvenus, y compris pour un élément de la [Feuille de route](#feuille-de-route). Voir [CONTRIBUTING.md](CONTRIBUTING.md) pour l'installation, les contrôles et les règles du projet.

## Licence, crédits et autrice

**Licence.** Le code est publié sous [licence MIT](LICENSE).

**Crédits.**

- *AI vs Human Text Detection Dataset (v1)* par silentone0725, [`silentone0725/ai-human-text-detection-v1`](https://huggingface.co/datasets/silentone0725/ai-human-text-detection-v1) sur Hugging Face Datasets, sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Appelé *recent* dans ce projet. D'après sa fiche, il compile des textes de HC3, RAID et M4GT-Bench, entre autres corpus. Modifications apportées ici : textes normalisés (`normalize_text`), dédoublonnés et redécoupés ; les données elles-mêmes ne sont pas redistribuées.
- Jeu de données par Ateeqq, [`Ateeqq/AI-and-Human-Generated-Text`](https://huggingface.co/datasets/Ateeqq/AI-and-Human-Generated-Text) sur Hugging Face Datasets, sous licence MIT. Appelé *abstracts* dans ce projet : des résumés scientifiques originaux et des résumés générés par IA à partir des mêmes titres.
- [Project Gutenberg](https://www.gutenberg.org/), pour les textes du domaine public utilisés dans les exemples de l'application (*The Declaration of Independence* et *La Guerre des Gaules* de César, traduite par W. A. McDevitte).
- Icônes : Lucide (licence ISC) — https://lucide.dev
- Illustrations : unDraw — https://undraw.co (utilisation libre, attribution non requise ; créditées avec gratitude)

**Autrice.** **Wendtoin Filomène Tania ZABRE** — Computer Science & Entrepreneurship student, Burkina Institute of Technology · [github.com/TaniaW777](https://github.com/TaniaW777)
