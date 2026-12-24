"""Map place and facility names the model finds to a Nigerian state.

A name is looked up whole first ("Ondo State", "Irrua", "FMC Owo", "ISTH"), after
dropping case, punctuation and suffixes like "State" or "LGA". Failing that, its words
are searched for a known town ("Federal Medical Centre, Owo" -> Ondo). Names that are
ambiguous on their own (Benin: city or country; Delta: state or Niger Delta) are only
matched whole. Names outside Nigeria return None.
"""
import re

STATES = [
    "Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", "Benue", "Borno", "Cross River",
    "Delta", "Ebonyi", "Edo", "Ekiti", "Enugu", "Gombe", "Imo", "Jigawa", "Kaduna", "Kano", "Katsina",
    "Kebbi", "Kogi", "Kwara", "Lagos", "Nasarawa", "Niger", "Ogun", "Ondo", "Osun", "Oyo", "Plateau",
    "Rivers", "Sokoto", "Taraba", "Yobe", "Zamfara", "FCT",
]

# Towns, LGAs and areas -> state. State capitals first, then places common in Lassa reports.
TOWNS = {
    "Abia": ["Umuahia", "Aba", "Olokoro", "Umuahia South", "Umuahia North", "Ohafia", "Arochukwu"],
    "Adamawa": ["Yola", "Mubi", "Numan", "Jimeta"],
    "Akwa Ibom": ["Uyo", "Eket", "Ikot Ekpene", "AkwaIbom"],
    "Anambra": ["Awka", "Onitsha", "Nnewi", "Ekwulobia"],
    "Bauchi": ["Toro", "Bogoro", "Azare", "Tafawa Balewa", "Misau", "Alkaleri", "Ningi", "Dass"],
    "Bayelsa": ["Yenagoa"],
    "Benue": ["Makurdi", "Otukpo", "Gboko", "Katsina-Ala", "Apa", "Agatu"],
    "Borno": ["Maiduguri", "Lassa", "Chibok", "Askira Uba", "Askira/Uba", "Biu", "Bama", "Gwoza"],
    "Cross River": ["Calabar", "Ogoja", "Ikom", "Obudu", "C River", "CRS", "CrossRiver"],
    "Delta": ["Asaba", "Warri", "Sapele", "Ughelli", "Agbor", "Oghara", "Toru-Ebe"],
    "Ebonyi": ["Abakaliki", "Abakiliki", "Izzi", "Igbeagu", "Nkaliki", "Ikwo", "Ohaukwu", "Afikpo",
               "Ezza", "Ishielu", "Ebonyi"],
    "Edo": ["Benin City", "Irrua", "Irua", "Ekpoma", "Auchi", "Uromi", "Igueben", "Ubiaja", "Esan",
            "Esan West", "Esan Central", "Esan North East", "Esan North-East", "Esan NE", "Esan South East",
            "Etsako", "Etsako West", "Etsako East", "Etsako Central", "Owan", "Okada", "Agenebode"],
    "Ekiti": ["Ado Ekiti", "Ado-Ekiti", "Ikere", "Ikole", "Oye"],
    "Enugu": ["Nsukka", "Enugu-Ezike", "Udi", "Awgu", "Okpara Square"],
    "Gombe": ["Kaltungo", "Billiri", "Dukku", "Kumo"],
    "Imo": ["Owerri", "Okigwe", "Orlu"],
    "Jigawa": ["Dutse", "Hadejia", "Babura", "Gumel", "Kazaure"],
    "Kaduna": ["Zaria", "Rigasa", "Chikun", "Kachia", "Kafanchan", "Kagoro", "Birnin Gwari", "Igabi"],
    "Kano": ["Wudil", "Bichi", "Rano"],
    "Katsina": ["Daura", "Funtua", "Malumfashi"],
    "Kebbi": ["Birnin Kebbi", "Argungu", "Yauri", "Zuru", "Jega"],
    "Kogi": ["Lokoja", "Okene", "Ankpa", "Idah", "Kabba", "Dekina"],
    "Kwara": ["Ilorin", "Offa", "Baruten", "Kaiama"],
    "Lagos": ["Ikeja", "Lekki", "Ikoyi", "Onikan", "Surulere", "Yaba", "Ikorodu", "Badagry", "Epe",
              "Victoria Island", "Lagos Island", "Mushin", "Alimosho", "Idi-Araba"],
    "Nasarawa": ["Lafia", "Keffi", "Akwanga", "Awe", "Nassarawa", "Karu", "Doma"],
    "Niger": ["Minna", "Bida", "Suleja", "Mokwa", "Kontagora", "Baro"],
    "Ogun": ["Abeokuta", "Sagamu", "Shagamu", "Ijebu Ode", "Ijebu-Ode", "Ota", "Ilaro"],
    "Ondo": ["Akure", "Owo", "Akungba", "Ore", "Ikare", "Okitipupa", "Ogbese", "Ose", "Ifon",
             "Akoko", "Akoko South West", "Akoko South East", "Akure South", "Akure North", "Ondo West",
             "Ondo East", "Owo LGA", "Idanre", "Ile-Oluji"],
    "Osun": ["Osogbo", "Oshogbo", "Ife", "Ile-Ife", "Ilesa", "Ilesha", "Ede", "Iwo"],
    "Oyo": ["Ibadan", "Saki", "Ogbomoso", "Iseyin", "Oyo town", "Igboho"],
    "Plateau": ["Jos", "Bokkos", "Mangu", "Pankshin", "Bukuro", "Shendam", "Barkin Ladi", "Langtang"],
    "Rivers": ["Port Harcourt", "PH", "Bonny", "Obio-Akpor", "Eleme"],
    "Sokoto": ["Tambuwal", "Wamakko"],
    "Taraba": ["Jalingo", "Wukari", "Takum", "Ibi", "Gembu", "Bali", "Zing", "Ardo-Kola"],
    "Yobe": ["Damaturu", "Potiskum", "Gashua", "Nguru"],
    "Zamfara": ["Gusau", "Kaura Namoda", "Talata Mafara"],
    "FCT": ["Abuja", "Federal Capital Territory", "Gwagwalada", "Kuje", "Asokoro", "Garki", "Wuse",
            "Kubwa", "Bwari", "Maitama"],
}

# Health facilities, by name or abbreviation -> state
FACILITIES = {
    "Edo": ["ISTH", "Irrua Specialist Teaching Hospital", "Irrua Specialist Hospital", "Irrua Hospital",
            "ISTH Irrua", "UBTH", "University of Benin Teaching Hospital", "Irrua Specialist"],
    "Ondo": ["FMC Owo", "Federal Medical Centre Owo", "UNIMEDTH", "Mother and Child Hospital Akure"],
    "Ebonyi": ["FETHA", "AE-FUTHA", "AEFUTHA", "Federal Teaching Hospital Abakaliki",
               "Alex Ekwueme Federal University Teaching Hospital"],
    "Kano": ["AKTH", "Aminu Kano Teaching Hospital", "Murtala Muhammad Specialist Hospital"],
    "Plateau": ["BHUTH", "Bingham University Teaching Hospital", "JUTH", "Jos University Teaching Hospital",
                "bhuth jos"],
    "Lagos": ["LUTH", "LASUTH", "Lagos University Teaching Hospital", "LUTHofficial",
              "Lagos State University Teaching Hospital", "Mainland Hospital"],
    "Oyo": ["UCH Ibadan", "University College Hospital Ibadan", "BUTH", "Bowen University Teaching Hospital"],
    "Osun": ["OAUTHC", "Obafemi Awolowo University Teaching Hospitals Complex"],
    "Cross River": ["UCTH", "University of Calabar Teaching Hospital"],
    "Benue": ["BSUTH", "Benue State University Teaching Hospital", "Benue Teaching Hospital"],
    "Kaduna": ["44 NARHK", "NARHK", "44NARHK", "44 Nigerian Army Reference Hospital", "Kaduna Army Hospital", "44 Ref Hospital",
               "44 Military Reference Hospital", "44 hospital",
               "Barau Dikko Teaching Hospital"],
    "FCT": ["Asokoro District Hospital", "National Hospital Abuja", "Gwagwalada Specialist Hospital",
            "Nisa Premier Hospital"],
    "Abia": ["FMC Umuahia", "Federal Medical Centre Umuahia"],
    "Delta": ["FMC Asaba", "Federal Medical Centre Asaba"],
    "Borno": ["UMTH", "University of Maiduguri Teaching Hospital"],
    "Rivers": ["RSUTH", "RSUTH PH", "UPTH", "University of Port Harcourt Teaching Hospital"],
    "Enugu": ["UNTH", "University of Nigeria Teaching Hospital", "ESUTH", "Enugu State University Teaching Hospital"],
    "Kogi": ["FMC Lokoja", "Federal Medical Centre Lokoja"],
    "Imo": ["FMC Owerri", "Federal Medical Centre Owerri"],
    "Nasarawa": ["FMC Keffi", "Federal Medical Centre Keffi", "DASH Lafia", "FUTH Lafia"],
    "Kebbi": ["FMC Birnin Kebbi", "Kebbi Medical Centre", "Federal Medical Centre Birnin Kebbi"],
    "Taraba": ["FMC Jalingo", "Federal Medical Centre Jalingo"],
    "Bauchi": ["ATBUTH", "Abubakar Tafawa Balewa University Teaching Hospital"],
    "Gombe": ["FTH Gombe", "Federal Teaching Hospital Gombe"],
    "Kwara": ["UITH", "University of Ilorin Teaching Hospital"],
}

# Too ambiguous to find inside a longer name; still matched when they are the whole name.
NO_PARTIAL = {"benin", "delta", "niger", "plateau", "rivers", "lassa", "awe", "ore", "ose", "apa", "bali",
              "zing", "ede", "ota", "ph", "udi", "ibi", "ife", "iwo", "oye", "epe", "ezza", "dass", "esan",
              "owan", "okada", "akoko", "etsako", "crs", "ebonyi"}
# Whole-name matches that are not a Nigerian state
NOT_A_STATE = {"benin", "benin republic", "republic of benin", "niger republic", "republic of niger",
               "niger delta", "nigeria", "naija", "ngr"}
SUFFIX_RE = re.compile(r"\b(state|states|govt|government|lga|lg|local government area|local government|"
                       r"area|council|metropolis|town|community)$")


def _key(name):
    s = re.sub(r"[^a-z0-9/ ]+", " ", name.lower().replace("’", "'"))
    s = re.sub(r"\s+", " ", s).strip()
    while True:
        t = SUFFIX_RE.sub("", s).strip()
        if t == s:
            break
        s = t
    return s.replace(" ", "").replace("/", "")


EXACT = {}
for state in STATES:
    EXACT[_key(state)] = state
    EXACT[_key(state) + "state"] = state        # "Edostate", "OndoState" written together
for table in (TOWNS, FACILITIES):
    for state, names in table.items():
        for n in names:
            EXACT[_key(n)] = state
EXACT.update({"benincity": "Edo", "fct": "FCT", "abujafct": "FCT", "crossriver": "Cross River",
              "akwaibom": "Akwa Ibom", "cr": "Cross River", "c river": "Cross River", "criver": "Cross River"})
for n in NOT_A_STATE:
    EXACT[_key(n)] = None

# Single words and word pairs findable inside longer names, longest first
PARTIAL = sorted({(k, v) for k, v in EXACT.items() if v and k not in NO_PARTIAL and len(k) >= 3
                  and not k.endswith("state")}, key=lambda kv: -len(kv[0]))
_WORD_KEYS = {}
for k, v in PARTIAL:
    _WORD_KEYS.setdefault(k, v)


def state_of(name):
    """The Nigerian state a place or facility name points to, or None."""
    k = _key(name)
    if k in EXACT:
        return EXACT[k]
    words = re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split()
    for n in (3, 2, 1):                       # longest run of words first
        for i in range(len(words) - n + 1):
            cand = "".join(words[i:i + n])
            if cand in _WORD_KEYS:
                return _WORD_KEYS[cand]
    return None
