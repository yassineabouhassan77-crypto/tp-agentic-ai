"""Génère les données de la synthèse SAV :
  - data/manuels/*.pdf      : manuels techniques (texte + figures/pictogrammes)
  - data/photos/*.png       : photos d'écran envoyées par les clients (ex : img_px200_01)
  - data/garanties.db       : registre des garanties (SQLite, ouvert en lecture seule par l'agent)

    uv run python partie_D_synthese/generer_donnees.py
"""
import sqlite3
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

DATA = Path(__file__).resolve().parent / "data"
ICONS = DATA / "_icones"
MANUELS = DATA / "manuels"
PHOTOS = DATA / "photos"
for d in (ICONS, MANUELS, PHOTOS):
    d.mkdir(parents=True, exist_ok=True)

ORANGE, ROUGE, VERT, BLEU, NOIR = (245, 140, 20), (220, 40, 40), (40, 170, 70), (30, 110, 220), (30, 30, 30)


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ----------------------------------------------------------------------------- pictogrammes
def picto_bourrage(d: ImageDraw.ImageDraw, x, y, s, c):
    """Feuille de papier froissée (zigzag) barrée d'une croix."""
    d.rectangle([x + s * .25, y + s * .12, x + s * .75, y + s * .88], outline=c, width=max(3, s // 25))
    pts = [(x + s * .25 + i * s * .0625, y + s * .5 + (s * .08 if i % 2 else -s * .08)) for i in range(9)]
    d.line(pts, fill=c, width=max(3, s // 25))
    d.line([x + s * .1, y + s * .1, x + s * .9, y + s * .9], fill=c, width=max(4, s // 18))
    d.line([x + s * .9, y + s * .1, x + s * .1, y + s * .9], fill=c, width=max(4, s // 18))


def picto_goutte(d, x, y, s, c):
    """Goutte d'encre à moitié vide."""
    cx, cy, r = x + s / 2, y + s * .62, s * .25
    d.polygon([(cx, y + s * .1), (cx - r, cy), (cx + r, cy)], outline=c, width=4)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c, width=4)
    d.pieslice([cx - r, cy - r, cx + r, cy + r], 0, 180, fill=c)


def picto_erreur(d, x, y, s, c):
    """Triangle d'avertissement avec point d'exclamation."""
    d.polygon([(x + s / 2, y + s * .1), (x + s * .1, y + s * .88), (x + s * .9, y + s * .88)], outline=c, width=6)
    d.line([x + s / 2, y + s * .35, x + s / 2, y + s * .65], fill=c, width=8)
    d.ellipse([x + s / 2 - 6, y + s * .72, x + s / 2 + 6, y + s * .72 + 12], fill=c)


def picto_wifi(d, x, y, s, c):
    """Symbole Wi-Fi (3 arcs + point)."""
    cx, cy = x + s / 2, y + s * .8
    for r in (s * .2, s * .38, s * .56):
        d.arc([cx - r, cy - r, cx + r, cy + r], 225, 315, fill=c, width=7)
    d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=c)


def picto_alim(d, x, y, s, c):
    """Symbole marche/arrêt."""
    m = s * .2
    d.arc([x + m, y + m, x + s - m, y + s - m], -60, 240, fill=c, width=7)
    d.line([x + s / 2, y + s * .1, x + s / 2, y + s * .5], fill=c, width=7)


def picto_globe(d, x, y, s, c):
    """Globe (connexion Internet)."""
    m = s * .12
    d.ellipse([x + m, y + m, x + s - m, y + s - m], outline=c, width=5)
    d.ellipse([x + s * .35, y + m, x + s * .65, y + s - m], outline=c, width=4)
    d.line([x + m, y + s / 2, x + s - m, y + s / 2], fill=c, width=4)


def sauver_icone(nom, fn, couleur, s=220):
    img = Image.new("RGB", (s, s), "white")
    fn(ImageDraw.Draw(img), 0, 0, s, couleur)
    p = ICONS / f"{nom}.png"
    img.save(p)
    return p


# ----------------------------------------------------------------------------- manuels PDF
def construire_manuel(fichier, titre, intro, pages):
    """pages = liste de sections : (titre_section, [paragraphes], [(icone, legende), ...] | None)"""
    st = getSampleStyleSheet()
    story = [Paragraph(titre, st["Title"]), Paragraph(intro, st["Italic"]), Spacer(1, 14)]
    for i, (sec, paras, figures) in enumerate(pages):
        story.append(Paragraph(sec, st["Heading2"]))
        for p in paras:
            story += [Paragraph(p, st["BodyText"]), Spacer(1, 6)]
        for icone, legende in figures or []:
            story += [RLImage(str(icone), width=3.2 * cm, height=3.2 * cm),
                      Paragraph(f"<b>{legende}</b>", st["BodyText"]), Spacer(1, 10)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(MANUELS / fichier), pagesize=A4).build(story)
    print("Manuel généré :", MANUELS / fichier)


def manuel_px200():
    i_alim = sauver_icone("px200_alimentation", picto_alim, VERT)
    i_bourr = sauver_icone("px200_bourrage", picto_bourrage, ORANGE)
    i_encre = sauver_icone("px200_encre", picto_goutte, ORANGE)
    i_err = sauver_icone("px200_erreur", picto_erreur, ROUGE)
    i_wifi = sauver_icone("px200_wifi", picto_wifi, BLEU)
    construire_manuel(
        "manuel_PX-200.pdf",
        "Imprimante PX-200 — Manuel d'utilisation et de dépannage",
        "Modèle PX-200 (jet d'encre, Wi-Fi). Conservez ce manuel pour toute demande d'assistance.",
        [
            ("1. Panneau de commande et voyants", [
                "Le panneau de commande de la PX-200 comporte un écran de 2,4 pouces, un bouton Marche, un bouton "
                "Reprise (OK) et un voyant d'état multicolore. Les pictogrammes ci-dessous s'affichent à l'écran "
                "pour signaler l'état de l'imprimante.",
                "Voyant vert fixe : l'imprimante est prête. Voyant vert clignotant : impression ou initialisation "
                "en cours. Voyant orange clignotant : une intervention de l'utilisateur est nécessaire. "
                "Voyant rouge clignotant rapidement : erreur interne.",
            ], [(i_alim, "Figure 1 — Pictogramme Marche/Arrêt (voyant vert) : imprimante sous tension et prête."),
                (i_bourr, "Figure 2 — Pictogramme Bourrage papier : feuille froissée barrée d'une croix, affiché en "
                          "orange avec le voyant orange clignotant.")]),
            ("2. Pictogrammes d'alerte", [
                "Les pictogrammes d'alerte apparaissent en orange (intervention requise) ou en rouge (erreur). "
                "Chaque pictogramme correspond à une procédure de la section 3.",
            ], [(i_encre, "Figure 3 — Pictogramme Niveau d'encre faible : goutte à moitié remplie, affichée en "
                          "orange. Le voyant orange clignote lentement."),
                (i_err, "Figure 4 — Pictogramme Erreur interne : triangle rouge avec point d'exclamation, "
                        "voyant rouge clignotant rapidement (code E-05)."),
                (i_wifi, "Figure 5 — Pictogramme Wi-Fi : bleu fixe = connecté, bleu clignotant = recherche du "
                         "réseau en cours.")]),
            ("3. Dépannage", [
                "<b>3.1 Bourrage papier (Figure 2, voyant orange clignotant).</b> Une feuille est coincée dans le "
                "chemin du papier. 1) Éteignez l'imprimante. 2) Ouvrez le capot arrière. 3) Retirez doucement la "
                "feuille coincée en la tirant avec les deux mains, sans la déchirer. 4) Vérifiez qu'aucun morceau "
                "de papier ne reste dans le rouleau. 5) Refermez le capot, rallumez l'imprimante et appuyez 3 "
                "secondes sur le bouton Reprise (OK). Si le pictogramme persiste, contactez le service après-vente.",
                "<b>3.2 Niveau d'encre faible (Figure 3).</b> Remplacez la cartouche indiquée à l'écran par une "
                "cartouche d'origine PX-INK. L'impression reste possible quelques pages.",
                "<b>3.3 Erreur interne E-05 (Figure 4, voyant rouge clignotant rapidement).</b> Débranchez "
                "l'imprimante pendant 60 secondes puis rebranchez-la. Si l'erreur persiste, ne démontez pas "
                "l'appareil et contactez le service après-vente avec le numéro de série.",
                "<b>3.4 Problème de connexion Wi-Fi (Figure 5 clignotant).</b> Rapprochez l'imprimante du routeur "
                "et relancez l'assistant Wi-Fi depuis le menu Paramètres > Réseau.",
            ], None),
            ("4. Garantie", [
                "La PX-200 bénéficie d'une garantie constructeur de 24 mois à compter de la date d'achat, sur "
                "présentation de la facture. La garantie ne couvre pas les cartouches, les dommages causés par "
                "l'utilisation de consommables non d'origine, les chutes ou l'humidité. Une extension de garantie "
                "de 12 mois peut être souscrite chez le distributeur.",
            ], None),
        ],
    )


def manuel_rt500():
    i_globe = sauver_icone("rt500_internet", picto_globe, VERT)
    i_err = sauver_icone("rt500_erreur", picto_erreur, ROUGE)
    construire_manuel(
        "manuel_RT-500.pdf",
        "Routeur Wi-Fi RT-500 — Guide de dépannage",
        "Routeur double bande RT-500.",
        [
            ("1. Voyants du routeur", [
                "Le voyant Internet indique l'état de la connexion au fournisseur d'accès.",
            ], [(i_globe, "Figure 1 — Pictogramme Internet (globe) : vert = connecté, orange = pas d'accès Internet."),
                (i_err, "Figure 2 — Pictogramme Alerte du routeur : triangle rouge, surchauffe ou mise à jour "
                        "du firmware échouée.")]),
            ("2. Dépannage", [
                "Pas d'accès Internet (globe orange) : vérifiez le câble WAN puis redémarrez le routeur. "
                "Alerte rouge : laissez refroidir l'appareil 10 minutes puis relancez la mise à jour du firmware.",
                "Le RT-500 est garanti 12 mois.",
            ], None),
        ],
    )


# ----------------------------------------------------------------------------- photo client
def photo_px200_01():
    """Simule la photo prise par le client : écran de la PX-200 avec le pictogramme bourrage + voyant orange."""
    W, H = 900, 600
    img = Image.new("RGB", (W, H), (70, 72, 78))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([60, 60, W - 60, H - 60], 30, fill=(40, 42, 46))          # façade
    d.rounded_rectangle([140, 120, 600, 450], 16, fill=(225, 232, 236))           # écran LCD
    picto_bourrage(d, 250, 150, 230, ORANGE)
    d.text((215, 395), "Erreur papier - appuyez sur OK", fill=NOIR, font=font(22))
    d.text((640, 120), "PX-200", fill=(210, 210, 210), font=font(40))
    halo = Image.new("RGB", (W, H), (0, 0, 0))                                     # voyant orange lumineux
    ImageDraw.Draw(halo).ellipse([690, 250, 770, 330], fill=ORANGE)
    img = ImageChops.screen(img, halo.filter(ImageFilter.GaussianBlur(18)))
    d = ImageDraw.Draw(img)
    d.ellipse([710, 270, 750, 310], fill=ORANGE)
    d.text((690, 320), "ETAT", fill=(200, 200, 200), font=font(20))
    d.ellipse([700, 380, 760, 440], outline=(180, 180, 180), width=4)
    d.text((714, 396), "OK", fill=(220, 220, 220), font=font(22))
    img = img.rotate(-3, expand=False, fillcolor=(70, 72, 78)).filter(ImageFilter.GaussianBlur(0.8))
    img.save(PHOTOS / "img_px200_01.png")
    print("Photo générée :", PHOTOS / "img_px200_01.png")


# ----------------------------------------------------------------------------- registre garanties
def registre_garanties():
    db = DATA / "garanties.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE garanties (
        numero_serie TEXT PRIMARY KEY, modele TEXT NOT NULL, client TEXT, date_achat TEXT NOT NULL,
        duree_mois INTEGER NOT NULL, type_garantie TEXT, revendeur TEXT)""")
    con.executemany("INSERT INTO garanties VALUES (?,?,?,?,?,?,?)", [
        ("PX200-0042", "PX-200", "Client A. Benali", "2025-03-15", 24, "Constructeur", "Electro Distribution Casablanca"),
        ("PX200-0007", "PX-200", "Client S. Idrissi", "2023-06-02", 24, "Constructeur", "Electro Distribution Rabat"),
        ("PX200-0115", "PX-200", "Client M. Alaoui", "2024-01-20", 36, "Constructeur + extension 12 mois", "Electro Distribution Casablanca"),
        ("RT500-0310", "RT-500", "Client K. Tazi", "2026-02-10", 12, "Constructeur", "Electro Distribution Marrakech"),
    ])
    con.commit()
    con.close()
    print("Registre généré :", db)


if __name__ == "__main__":
    manuel_px200()
    manuel_rt500()
    photo_px200_01()
    registre_garanties()
