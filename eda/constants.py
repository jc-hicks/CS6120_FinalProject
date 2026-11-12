from pathlib import Path
#input data directories
DATA_DIR = Path("data/nusax")
MT_DIR = DATA_DIR / "mt"
LEXICON_DIR = DATA_DIR / "lexicon"

#output data directories
FIGURES_DIR = Path("eda/figures")
TABLES_DIR = Path("eda/tables")

#Short hand representation of language data files
LANGS = {
    "ace": "acehnese",
    "ban": "balinese",
    "bjn": "banjarese",
    "bbc": "toba_batak",
    "bug": "buginese",
    "jav": "javanese",
    "mad": "madurese",
    "min": "minangkabau",
    "nij": "ngaju",
    "sun": "sundanese",
}
IND = "indonesian"
ENG = "english"


