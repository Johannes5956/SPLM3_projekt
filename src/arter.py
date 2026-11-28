"""Fælles artsgrupper for Holstebro og Aarhus.

Begge kommuner oversættes til de samme grupper, så de kan bruges i samme model.
None betyder "ikke en træbevoksning" (bryn, krat, mose, vej osv.); de rækker
springes over i trin 1. En kode, der ikke står her, giver en advarsel, så den
kan tilføjes.
"""

ARTSGRUPPER = ["bøg", "eg", "andet_løv", "gran", "ædelgran", "fyr", "lærk", "andet_nål"]

# Holstebro: feltet "species" i stands
HOLSTEBRO = {
    "Beech": "bøg",
    "Oak": "eg", "Red oak": "eg",
    "Other foliage": "andet_løv", "Mixed foliage": "andet_løv", "Silver birch": "andet_løv",
    "Common lime": "andet_løv", "Wild cherry": "andet_løv", "Common alder": "andet_løv",
    "Sycamore": "andet_løv", "Hybridaspen": "andet_løv", "Poplar": "andet_løv", "Aspen": "andet_løv",
    "Norway spruce": "gran", "Sitka spruce": "gran", "Serbian spruce": "gran",
    "European silver fir": "ædelgran", "Caucasian fir": "ædelgran", "Grand fir": "ædelgran",
    "Noble fir": "ædelgran",
    "Scots pine": "fyr", "Lodgepole pine": "fyr", "Mountain pine": "fyr", "Mountainpine": "fyr",
    "Austrian pine": "fyr",
    "Larch": "lærk", "Hybrid larch": "lærk", "Japanese larch": "lærk", "European larch": "lærk",
    "Douglas fir": "andet_nål", "Western red cedar": "andet_nål", "Western hemlock": "andet_nål",
    "Lawson cypress": "andet_nål", "Other conifer": "andet_nål", "Mixed conifer": "andet_nål",
    # ikke træbevoksning
    "Forest edge": None, "Brushwood": None, "Uncultivated": None, "Natural succession": None,
    "Øvrige arealer": None, "Mose": None,
}

# Aarhus: feltet "anvendelse" (træartskode)
AARHUS = {
    "BØG": "bøg",
    "EG": "eg", "REG": "eg",
    "ASK": "andet_løv", "ÆR": "andet_løv", "ALØ": "andet_løv", "BLØ": "andet_løv",
    "BIR": "andet_løv", "REL": "andet_løv", "KIR": "andet_løv", "POP": "andet_løv",
    "LIN": "andet_løv", "AVN": "andet_løv", "LØN": "andet_løv", "BLN": "andet_løv",
    "HEL": "andet_løv",
    "RGR": "gran", "SGR": "gran", "OMO": "gran",
    "ÆGR": "ædelgran", "NGR": "ædelgran", "NOB": "ædelgran", "ABI": "ædelgran",
    "SKF": "fyr",
    "LÆR": "lærk",
    "DGR": "andet_nål", "TSU": "andet_nål", "CYP": "andet_nål", "THU": "andet_nål",
    "ANÅ": "andet_nål",
    # ikke træbevoksning
    "UBV": None, "KRA": None, "BUS": None, "GRÆ": None, "MOS": None, "VÆR": None,
}
