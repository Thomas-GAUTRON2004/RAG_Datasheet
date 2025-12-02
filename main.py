from PIL import Image
from transformers import AutoTokenizer, AutoProcessor, AutoModelForImageTextToText, TextIteratorStreamer
from threading import Thread
from huggingface_hub import login
import fitz
import json
import re
import torch
from torch.cuda.amp import autocast, GradScaler

class ConversationManager:
    """Gère l'historique de conversation pour maintenir le contexte"""
    def __init__(self):
        self.messages = []
        self.model = None
        self.processor = None
        self.scaler = GradScaler()  # Pour le mixed precision

    def load_model(self):
        """Charge le modèle et le processeur avec optimisation mémoire"""
        model_path = "google/gemma-3-4b-it"
        # Charge le modèle en float16 pour économiser de la mémoire
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        return self.model, self.processor

    def add_user_message(self, text, image_paths=None):
        """Ajoute un message utilisateur à l'historique"""
        content = []
        if image_paths:
            for image_path in image_paths:
                content.append({"type": "image", "image": f"file://{image_path}"})
        content.append({"type": "text", "text": text})
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, text):
        """Ajoute une réponse de l'assistant à l'historique"""
        self.messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": text}]
        })

    def ask_question(self, question, image_paths=None, max_new_tokens=4096):
        """Pose une question en conservant le contexte"""
        # Ajoute la nouvelle question à l'historique
        self.add_user_message(question, image_paths)
        # Prépare les inputs avec tout l'historique
        text = self.processor.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=True
        )
        # Prépare les images (seulement celles du message actuel)
        images = []
        if image_paths:
            for image_path in image_paths:
                img = Image.open(image_path)
                images.append(img)
                # img.close()  # Ferme l'image pour libérer la mémoire - REMOVED THIS LINE

        # Tokenize avec ou sans image
        with torch.no_grad():  # Désactive le calcul des gradients pour économiser de la mémoire
            if images:
                inputs = self.processor(
                    text=[text],
                    images=images,
                    padding=True,
                    return_tensors="pt"
                )
            else:
                inputs = self.processor(
                    text=[text],
                    padding=True,
                    return_tensors="pt"
                )
            inputs = inputs.to(self.model.device)

        print("Génération en cours...")
        streamer = TextIteratorStreamer(
            self.processor.tokenizer,
            skip_special_tokens=True
        )
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            streamer=streamer
        )

        # Utilisation du mixed precision
        with autocast():
            thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()

        # Capture la réponse
        full_response = ""
        for new_text in streamer:
            print(new_text, end="", flush=True)
            full_response += new_text
        thread.join()
        print()

        # Nettoie la réponse
        clean_response = full_response # Initialize clean_response here
        if "model\n" in full_response:
            clean_response = full_response.split("model\n")[-1]
        elif text in full_response:
            clean_response = full_response.replace(text, "").strip()

        # Ajoute seulement la réponse nettoyée à l'historique
        self.add_assistant_message(clean_response)

        return clean_response

    def reset_conversation(self):
        """Réinitialise l'historique de conversation"""
        self.messages = []

    def get_history(self):
        """Retourne l'historique complet"""
        return self.messages

def extraire_sommaire_pdf(pdf_path):
    """Extrait la table des matières d'un PDF"""
    pdf_document = fitz.open(pdf_path)
    sommaire = pdf_document.get_toc()
    pdf_document.close()
    return sommaire_to_text(sommaire)


def sommaire_to_text(sommaire):
    """Convertit le sommaire en texte formaté"""
    text = ""
    for item in sommaire:
        niveau, titre, page = item[0], item[1], item[2]
        indentation = "  " * (niveau - 1)
        text += f"{indentation}• {titre} (page {page})\n"
    return text


def extraire_page_pdf_en_image(pdf_path, page_number, output_path=None, dpi=300):
    """
    Extrait une page spécifique d'un PDF et la convertit en image

    Args:
        pdf_path: chemin du fichier PDF
        page_number: numéro de la page (commence à 0)
        output_path: chemin de sauvegarde de l'image (optionnel)
        dpi: résolution de l'image (300 par défaut pour bonne qualité)

    Returns:
        chemin de l'image créée
    """
    pdf_document = fitz.open(pdf_path)

    # Récupère la page
    page = pdf_document[page_number]

    # Convertit en image avec bonne résolution
    zoom = dpi / 72  # 72 DPI est la résolution par défaut
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)

    # Génère le nom du fichier si non fourni
    if output_path is None:
        output_path = f"page_{page_number + 1}.png"

    # Sauvegarde l'image
    pix.save(output_path)

    pdf_document.close()

    return output_path


def extraire_pages_multiples(pdf_path, page_numbers, output_dir="/tmp", dpi=300):
    """
    Extrait plusieurs pages d'un PDF en images

    Args:
        pdf_path: chemin du fichier PDF
        page_numbers: liste des numéros de pages (commence à 0)
        output_dir: dossier de sauvegarde
        dpi: résolution

    Returns:
        liste des chemins des images créées
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    image_paths = []
    for page_num in page_numbers:
        output_path = f"{output_dir}/page_{page_num + 1}.png"
        path = extraire_page_pdf_en_image(pdf_path, page_num, output_path, dpi)
        image_paths.append(path)

    return image_paths


def extraire_pages_du_json(response_text):
    """
    Extrait les numéros de pages depuis la réponse JSON du modèle

    Args:
        response_text: texte de réponse contenant le JSON

    Returns:
        liste des numéros de pages (ajustés pour index 0)
    """
    try:
        # Cherche le JSON dans la réponse
        json_match = re.search(r'\{[^}]+\}', response_text)
        if json_match:
            json_str = json_match.group()
            data = json.loads(json_str)

            # Récupère les pages (ajuste de 1 car PDF commence à 0)
            pages = data.get('page', data.get('pages', []))
            return [p - 1 for p in pages]  # Convertit en index 0
    except:
        pass

    # Méthode alternative: cherche des patterns comme [1,4,7]
    array_match = re.search(r'\[[\d,\s]+\]', response_text)
    if array_match:
        array_str = array_match.group()
        pages = json.loads(array_str)
        return [p - 1 for p in pages]

    return []


# ============ EXEMPLE D'UTILISATION COMPLET ============s

# Initialisation
conversation = ConversationManager()
conversation.load_model()

pdf_path = "pdf/ne555.pdf"

# Étape 1: Demander au modèle quelles pages sont nécessaires
sommaire = extraire_sommaire_pdf(pdf_path)
print("Sommaire du PDF:")
print(sommaire)
print("\n" + "="*50 + "\n")

question_utilisateur = "Qu'elle est la tention d'alimentation maximal du NE555 ?"

response1 = conversation.ask_question(
    "<Préambule>"
    "Valable à chaque fois que l'utilisateur te pose une question"
    "Avant de répondre à la sous question, tu dois réfléchir à l'écrit pendant au MINIMUM 2 ou 3 phrases.\n"
    "</Préambule>"

    f"Voici le sommaire de la datasheet du NE555:\n{sommaire}\n\n"
    f"Question: {question_utilisateur}\n\n"
    "Réponds UNIQUEMENT avec un JSON au format suivant:\n"
    '{"question": "question posée", "pages": [1, 4, 7]}\n\n'
    "Quelles pages dois-je te fournir pour répondre à cette question?"
)

print("\n" + "="*50)
print("Réponse du modèle:")
print(response1)
print("="*50 + "\n")

# Étape 2: Extraire les pages demandées
pages_demandees = extraire_pages_du_json(response1)
print(f"Pages identifiées: {[p+1 for p in pages_demandees]}")

if pages_demandees:
    # Extraire les images des pages
    image_paths = extraire_pages_multiples(pdf_path, pages_demandees)
    print(f"Images créées: {image_paths}")

    # Étape 4: Demander une synthèse finale
    response_final = conversation.ask_question(
        f"Maintenant que tu as analysé toutes les pages nécessaires, "
        f"donne-moi une réponse complète et précise à la question: {question_utilisateur}"
        "Tu l'ajoutera à la section 'final_answer'",
        image_paths = image_paths
    )

    print("\n" + "="*50)
    print("RÉPONSE FINALE:")
    print(response_final)
    print("="*50)

    print("Historique des réponses")
    print(conversation.get_history())
else:
    print("Aucune page identifiée, réessaie avec une autre formulation.")