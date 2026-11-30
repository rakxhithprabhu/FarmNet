"""Agronomic metadata, descriptions, and management actions for crop disease classes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiseaseDetails:
    """Structured agronomic details for a detected plant condition."""

    crop: str
    disease_name: str
    is_healthy: bool
    status: str
    description: str
    suggested_action: str


_CROP_NAME_OVERRIDES: dict[str, str] = {
    "Cherry_(including_sour)": "Cherry (Sour)",
    "Corn_(maize)": "Corn (Maize)",
    "Pepper,_bell": "Bell Pepper",
}

_DISEASE_DETAILS: dict[str, tuple[str, str]] = {
    "Apple___Black_rot": (
        "Fungal infection caused by Botryosphaeria obtusa producing frog-eye leaf spots and fruit rot.",
        "Prune dead wood and mummified fruit; apply Captan + Thiophanate-methyl fungicide during early season.",
    ),
    "Apple___Cedar_apple_rust": (
        "Fungal rust causing bright orange-yellow lesions on upper leaf surfaces.",
        "Apply Myclobutanil fungicide at pink bud to petal fall stages and remove nearby juniper hosts if possible.",
    ),
    "Apple___healthy": (
        "The apple leaf shows normal coloration and vigor with no visible lesions or fungal growth.",
        "No chemical treatment needed. Maintain balanced fertilization, pruning, and routine orchard monitoring.",
    ),
    "Blueberry___healthy": (
        "The blueberry foliage appears healthy with no signs of leaf spot, blight, or viral stress.",
        "No treatment needed. Maintain acidic soil pH (4.5-5.5) and consistent drip irrigation.",
    ),
    "Cherry_(including_sour)___Powdery_mildew": (
        "Fungal disease caused by Podosphaera clandestina forming white powdery patches on leaves and shoots.",
        "Improve canopy airflow through pruning and apply sulfur-based or Myclobutanil fungicide sprays.",
    ),
    "Cherry_(including_sour)___healthy": (
        "The cherry leaf is healthy with uniform green tissue and no powdery mildew or spot symptoms.",
        "No treatment needed. Continue preventive orchard sanitation and balanced nutrient management.",
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "Fungal disease causing rectangular gray-to-tan lesions restricted by leaf veins, reducing photosynthesis.",
        "Rotate crops, manage residue, plant resistant hybrids, and apply Azoxystrobin + Propiconazole if severe.",
    ),
    "Corn_(maize)___Common_rust_": (
        "Fungal infection (Puccinia sorghi) producing cinnamon-brown pustules on both leaf surfaces.",
        "Monitor hybrid susceptibility; apply Mancozeb or Propiconazole fungicide if pustules spread rapidly.",
    ),
    "Corn_(maize)___Northern_Leaf_Blight": (
        "Fungal blight (Exserohilum turcicum) forming long, cigar-shaped gray-green to tan lesions.",
        "Use resistant varieties, rotate away from maize, and apply Azoxystrobin fungicide at early tasseling if needed.",
    ),
    "Corn_(maize)___healthy": (
        "The maize leaf is healthy and free of rust pustules, gray leaf spot, or blight lesions.",
        "No treatment needed. Maintain adequate nitrogen nutrition and weed control.",
    ),
    "Grape___Black_rot": (
        "Fungal disease (Guignardia bidwellii) creating reddish-brown circular leaf spots with dark borders.",
        "Remove mummified berries and infected canes; apply Mancozeb or Myclobutanil starting at early shoot growth.",
    ),
    "Grape___Esca_(Black_Measles)": (
        "Complex fungal trunk disease causing interveinal striping ('tiger stripes') and berry spotting.",
        "Prune out dead cordons during dry weather, protect pruning wounds, and remove severely declined vines.",
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "Fungal leaf spot causing irregular dark brown patches that can lead to premature defoliation.",
        "Apply copper-based fungicide or Mancozeb and improve trellis airflow to reduce leaf wetness.",
    ),
    "Grape___healthy": (
        "The grapevine leaf appears vigorous and free of necrotic spots or fungal lesions.",
        "No treatment needed. Maintain canopy thinning and standard vineyard scouting.",
    ),
    "Orange___Haunglongbing_(Citrus_greening)": (
        "Bacterial disease (Candidatus Liberibacter) spread by citrus psyllids, causing blotchy leaf mottling.",
        "Control Asian citrus psyllid vectors promptly, remove severely infected trees, and use certified disease-free stock.",
    ),
    "Peach___Bacterial_spot": (
        "Bacterial infection (Xanthomonas arboricola) causing angular water-soaked spots that drop out ('shot-hole').",
        "Apply dormant copper sprays or recommended bactericides and avoid overhead irrigation.",
    ),
    "Peach___healthy": (
        "The peach leaf is healthy with smooth green foliage and no bacterial shot-hole lesions.",
        "No treatment needed. Continue balanced fertilization and seasonal pruning.",
    ),
    "Pepper,_bell___Bacterial_spot": (
        "Bacterial infection causing small water-soaked lesions that turn dark brown/black on leaves and fruit.",
        "Spray copper hydroxide + Mancozeb, use pathogen-free seed, and avoid working in wet fields.",
    ),
    "Pepper,_bell___healthy": (
        "The bell pepper leaf is healthy with no bacterial spots, mosaic mottling, or curling.",
        "No treatment needed. Maintain steady moisture and calcium-rich nutrition.",
    ),
    "Potato___Early_blight": (
        "Fungal infection (Alternaria solani) characterized by dark brown concentric target-ring lesions.",
        "Apply Mancozeb or Chlorothalonil fungicide, practice crop rotation, and avoid water stress.",
    ),
    "Potato___Late_blight": (
        "Aggressive oomycete disease (Phytophthora infestans) producing water-soaked dark blotches and white mold.",
        "Apply Metalaxyl + Mancozeb immediately, destroy infected foliage, and avoid overhead watering.",
    ),
    "Potato___healthy": (
        "The potato foliage looks healthy with no early or late blight lesions.",
        "No treatment needed. Inspect lower leaves regularly during cool, humid weather.",
    ),
    "Raspberry___healthy": (
        "The raspberry leaf is healthy with uniform color and no fungal spots or viral curling.",
        "No treatment needed. Maintain good cane spacing and drip irrigation.",
    ),
    "Soybean___healthy": (
        "The soybean leaf shows healthy green tissue without rust, blight, or pest injury.",
        "No treatment needed. Continue routine field scouting during pod development.",
    ),
    "Squash___Powdery_mildew": (
        "Fungal infection forming white, talcum-like powdery spots on upper and lower leaf surfaces.",
        "Apply sulfur, potassium bicarbonate, or Chlorothalonil fungicide and remove heavily infected leaves.",
    ),
    "Strawberry___Leaf_scorch": (
        "Fungal disease (Diplocarpon earliana) creating irregular dark purple-to-brown spots that coalesce.",
        "Remove infected leaves after harvest, improve air circulation, and apply Captan or Myclobutanil.",
    ),
    "Strawberry___healthy": (
        "The strawberry leaf is healthy with no purple scorch lesions or edge necrosis.",
        "No treatment needed. Keep mulch clean and irrigate at the root zone.",
    ),
    "Tomato___Bacterial_spot": (
        "Bacterial disease causing dark, greasy, water-soaked spots on leaves and raised scabs on fruit.",
        "Apply copper hydroxide spray, remove severely affected foliage, and sanitize tools between plants.",
    ),
    "Tomato___Early_blight": (
        "Fungal disease (Alternaria solani) causing concentric bullseye rings on older lower leaves.",
        "Prune lower infected leaves, mulch soil to prevent splash, and apply Chlorothalonil or Copper Oxychloride.",
    ),
    "Tomato___Late_blight": (
        "Severe oomycete disease (Phytophthora infestans) causing rapidly expanding dark water-soaked lesions.",
        "Apply Mancozeb 75% WP or Metalaxyl + Mancozeb promptly and isolate or remove heavily infected plants.",
    ),
    "Tomato___Leaf_Mold": (
        "Fungal infection (Passalora fulva) causing pale yellow upper spots and olive-green mold underneath.",
        "Lower greenhouse/canopy humidity, increase ventilation, and apply Chlorothalonil fungicide.",
    ),
    "Tomato___Septoria_leaf_spot": (
        "Fungal disease producing numerous small circular spots with dark margins and tan centers.",
        "Remove affected lower leaves, water at the base only, and apply Mancozeb or Chlorothalonil.",
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Pest infestation causing fine yellow stippling on leaves and delicate webbing on undersides.",
        "Spray Abamectin or Spiromesifen miticide (or insecticidal soap/neem oil) focusing on leaf undersides.",
    ),
    "Tomato___Target_Spot": (
        "Fungal infection (Corynespora cassiicola) forming brown necrotic lesions with concentric rings.",
        "Improve canopy airflow, avoid excess nitrogen, and apply Azoxystrobin fungicide.",
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "Viral disease transmitted by whiteflies causing severe upward leaf curling, yellowing, and stunting.",
        "No direct viral cure; control whiteflies with Imidacloprid or sticky traps and rogue infected plants.",
    ),
    "Tomato___Tomato_mosaic_virus": (
        "Viral infection causing light/dark green mosaic mottling, leaf distortion, and reduced yield.",
        "No chemical cure; remove and destroy infected plants, wash hands/tools with soap or 10% milk/bleach.",
    ),
    "Tomato___healthy": (
        "The tomato leaf is healthy with vibrant green coloration and no fungal, bacterial, or viral symptoms.",
        "No treatment needed. Maintain consistent watering, staking, and preventive scouting.",
    ),
}


def format_class_label(disease_class: str) -> tuple[str, str, bool]:
    """Parse a raw PlantVillage class string into (crop, condition, is_healthy)."""
    if "___" in disease_class:
        raw_crop, raw_condition = disease_class.split("___", 1)
    else:
        raw_crop, raw_condition = "Crop", disease_class

    crop = _CROP_NAME_OVERRIDES.get(raw_crop, raw_crop.replace("_", " "))
    is_healthy = raw_condition.strip().lower() == "healthy"
    condition = "Healthy" if is_healthy else raw_condition.replace("_", " ").strip()
    return crop, condition, is_healthy


def get_disease_details(disease_class: str) -> DiseaseDetails:
    """Return structured description and management advice for any disease class."""
    crop, condition, is_healthy = format_class_label(disease_class)
    status = "Healthy" if is_healthy else "Diseased"

    if disease_class in _DISEASE_DETAILS:
        description, suggested_action = _DISEASE_DETAILS[disease_class]
    elif is_healthy:
        description = f"The {crop.lower()} leaf appears healthy with no visible disease symptoms."
        suggested_action = "No treatment needed. Continue standard irrigation, nutrition, and monitoring."
    else:
        description = f"Detected symptoms consistent with {condition} on {crop}."
        suggested_action = (
            f"Isolate affected {crop.lower()} foliage, avoid overhead irrigation, and consult a local "
            "agronomist for targeted fungicide or bactericide treatment."
        )

    return DiseaseDetails(
        crop=crop,
        disease_name=condition,
        is_healthy=is_healthy,
        status=status,
        description=description,
        suggested_action=suggested_action,
    )
