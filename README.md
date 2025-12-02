# RAG DATASHEET

## Description

Ce projet permet d’interroger automatiquement une datasheet PDF grâce à un modèle multimodal Gemma 3.
Le script :

1. extrait le sommaire d’un PDF,
2. demande au modèle quelles pages sont nécessaires pour répondre à une question,
3. convertit uniquement ces pages en images,
4. laisse le modèle analyser ces pages et produire la réponse finale.

L’objectif est de limiter la quantité d’information envoyée au modèle tout en conservant un contexte complet.

---

## Fonctionnement

### Pipeline

1. Extraction du sommaire du PDF (PyMuPDF).
2. Le modèle analyse le sommaire et renvoie un JSON contenant les numéros de pages à examiner.
3. Les pages demandées sont converties en images (300 DPI).
4. Une nouvelle requête est envoyée au modèle avec ces images pour obtenir la réponse finale.
5. L’ensemble des échanges est conservé dans un gestionnaire de conversation.

### Principales classes / fonctions

* **ConversationManager** : gestion du contexte, chargement du modèle, génération de réponses, support des images.
* **extraire_sommaire_pdf**, **extraire_page_pdf_en_image**, **extraire_pages_multiples** : utilitaires PDF.
* **extraire_pages_du_json** : extrait les pages depuis la réponse du modèle.

---

## Installation

Les dépendances se trouvent dans `requirements.txt` :

```bash
pip install -r requirements.txt
```

Si le modèle nécessite une authentification Hugging Face :

```bash
huggingface-cli login
```

---

## Exemple d'utilisation

L’exemple fourni dans le script montre :

1. l’initialisation du modèle,
2. l’extraction du sommaire,
3. la demande des pages pertinentes au modèle,
4. l’extraction des pages correspondantes,
5. la génération de la réponse finale.
