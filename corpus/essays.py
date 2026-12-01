"""School-essay helpers: consistent placeholder filling (decision 003 §7).

Human essays in PERSUADE/ELLIPSE-derived datasets carry anonymisation tokens (Generic_Name, STUDENT_NAME,
Generic_School, ...), ASAP essays carry @PERSON1-style tags, and AI essays often carry letter placeholders such as
"[Your Name]" or "[Senator's Name]". Left as they are, they would let a detector learn the dataset instead of the
writing (human essays have Generic_Name, AI essays have [Your Name]). `fill_placeholders` replaces every known token
with a plausible value, the same token always by the same value within one essay, the choices seeded by `seed`
(the corpus builders pass h(text[:200])). Unknown bracketed text (e.g. "[The smog]", a quotation edit) is left alone.
"""
import random
import re

FIRST = ("Emma Liam Olivia Noah Ava Ethan Sophia Mason Isabella Lucas Mia Jacob Amelia Logan Harper James Ella "
         "Benjamin Chloe Daniel Grace Samuel Lily Henry Zoe Owen Nora Caleb Leah Isaac Maya Aaron Ruby Adrian "
         "Hannah Julian Sara Miguel Aisha Omar Priya Wei Hiro Fatima Carlos Elena Diego Nadia Tariq").split()
LAST = ("Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez Hernandez Lopez Gonzalez Wilson "
        "Anderson Thomas Taylor Moore Jackson Martin Lee Perez Thompson White Harris Sanchez Clark Ramirez Lewis "
        "Robinson Walker Young Allen King Wright Scott Torres Nguyen Hill Flores Green Adams Nelson Baker Hall "
        "Rivera Campbell Mitchell Carter Roberts Patel Kim Chen Okafor Novak").split()
SCHOOLS = ("Lincoln High School", "Westfield Middle School", "Jefferson High School", "Riverside Academy",
           "Oak Ridge High School", "Maple Grove Middle School", "Central High School", "Hillcrest High School",
           "Washington Middle School", "Lakeview High School", "Roosevelt High School", "Pine Valley School")
CITIES = ("Springfield", "Riverside", "Fairview", "Madison", "Georgetown", "Franklin", "Clinton", "Salem", "Greenville",
          "Bristol", "Dayton", "Ashland", "Milton", "Oxford", "Burlington", "Marion")
STATES = ("Ohio", "Texas", "Virginia", "Oregon", "Georgia", "Michigan", "Colorado", "Florida", "Arizona", "Iowa")
ORGS = ("the city council", "Greenfield Library", "the Youth Center", "Northside Hospital", "the Science Club",
        "the local newspaper", "Harbor Bank", "the Parks Department")
MONTHS = ("January February March April May June July August September October November December").split()
STREETS = ("Maple Street", "Oak Avenue", "Pine Road", "Cedar Lane", "Elm Street", "Hillside Drive")
STORES = ("Corner Market", "Sunrise Cafe", "Blue Lake Diner", "Main Street Books", "Golden Wok", "Park Hotel")
LANGS = ("Spanish", "French", "Arabic", "Mandarin", "Vietnamese", "Portuguese")


def _person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _value(kind, rng):
    k = kind.lower()
    if k in ("generic_name", "proper_name", "proepr_name", "student_name", "other_name", "relative_name", "person",
             "name", "your name", "full name", "your full name"):
        return rng.choice(FIRST) if k in ("generic_name", "proper_name", "proepr_name", "relative_name", "other_name",
                                          "person") else _person(rng)
    if k in ("teacher_name", "principal's name", "principal"):
        return f"{rng.choice(('Mr.', 'Ms.', 'Mrs.', 'Dr.'))} {rng.choice(LAST)}"
    if k in ("senator's name", "state senator's name", "state senator", "senator", "senator's last name",
             "recipient's name"):
        return f"Senator {rng.choice(LAST)}"
    if k in ("last name", "your last name"):
        return rng.choice(LAST)
    if k in ("first name", "your first name"):
        return rng.choice(FIRST)
    if k in ("generic_school", "school_name", "school's name", "school name", "your school", "school", "swoon_school",
             "organization", "class_name"):
        return rng.choice(SCHOOLS) if "class" not in k and k != "organization" else rng.choice(ORGS)
    if k in ("generic_city", "location_name", "location", "city", "your city"):
        return rng.choice(CITIES)
    if k in ("state", "your state"):
        return rng.choice(STATES)
    if k in ("address_name", "street_address", "your address", "address", "senator's address",
             "state senator's address", "school's address", "school address", "senator's office address"):
        return f"{rng.randint(10, 999)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"
    if k in ("city_state_zip_code", "city, state, zip", "city, state zip code", "city, state, zip code"):
        return f"{rng.choice(CITIES)}, {rng.choice(STATES)} {rng.randint(10000, 99999)}"
    if k in ("email_address", "email address", "your email", "email"):
        return f"{rng.choice(FIRST).lower()}{rng.randint(1, 99)}@example.com"
    if k in ("phone_number", "phone number", "your phone number"):
        return f"555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    if k in ("month_day_year", "day_month_year", "date", "today's date"):
        return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, {rng.choice((2019, 2020, 2021, 2022))}"
    if k == "month":
        return rng.choice(MONTHS)
    if k in ("store_name", "restaurant_name", "hotel_name", "sports_name"):
        return rng.choice(STORES)
    if k == "language_name":
        return rng.choice(LANGS)
    if k == "job title":
        return rng.choice(JOB_TITLES)
    if k in ("your grade", "grade"):
        return f"{rng.choice(('7th', '8th', '9th', '10th', '11th'))} grade"
    if k == "time":
        return f"{rng.randint(1, 12)}:{rng.choice(('00', '15', '30', '45'))}"
    if k == "money":
        return f"${rng.randint(5, 500)}"
    if k == "percent":
        return f"{rng.randint(5, 95)}%"
    if k == "num":
        return str(rng.randint(2, 60))
    if k in ("caps", "dr"):
        return rng.choice(LAST) if k == "caps" else f"Dr. {rng.choice(LAST)}"
    return None


# PERSUADE/ELLIPSE-style tokens (case-insensitive variants and common typos; Generic_* may be glued to a next word)
_TOKEN = re.compile(r"\b(Generic_(?:Name|School|City)s?|(?:STUDENT|TEACHER|SCHOOL|PROPER|PROEPR|RELATIVE|OTHER|LOCATION|"
                    r"ADDRESS|STORE|RESTAURANT|HOTEL|LANGUAGE|CLASS|SPORTS)_NAME|SWOON_SCHOOL|MONTH_DAY_YEAR|"
                    r"DAY_MONTH_YEAR|PHONE_NUMBER|STREET_ADDRESS|EMAIL_ADDRESS|CITY_STATE_ZIP_CODE)", re.IGNORECASE)
# letter placeholders in AI essays
_BRACKET = re.compile(r"\[((?:Your|Senator's|State Senator's|Principal's|School's|Recipient's)?\s*(?:Full |First |Last )?"
                      r"(?:Name|name|Address|Email Address|Email|Phone Number|Date|Grade|School|School Name|City|State|"
                      r"City, State,? ZIP(?: Code)?|Office Address|Title)|State Senator|Senator|Principal|"
                      r"Today's Date)\]")
# any other short bracketed placeholder naming a slot ("[Landlord's name]", "[Title]", "[Your grade/role]")
_GENERIC = re.compile(r"\[((?:[A-Z][A-Za-z'/&-]*|of|the|your|or|and)(?:[ /][A-Za-z'/&-]+){0,4})\]")
_SLOT = [("email", "email"), ("phone", "phone_number"), ("address", "address"), ("date", "date"),
         ("company", "organization"), ("organi", "organization"), ("school", "school"), ("university", "school"),
         ("city", "city"), ("state", "state"), ("grade", "grade"), ("title", "job title"), ("role", "job title"),
         ("position", "job title"), ("number", "num"), ("amount", "money"), ("name", "full name")]
JOB_TITLES = ("Project Coordinator", "Operations Manager", "Student Representative", "Research Assistant",
              "Team Lead", "Program Officer")
# ASAP tags: @PERSON1, @CAPS12, @LOCATION3, ...
_ASAP = re.compile(r"@(PERSON|ORGANIZATION|LOCATION|DATE|TIME|MONEY|PERCENT|MONTH|NUM|CAPS|DR|CITY|STATE|EMAIL)(\d+)")


def fill_placeholders(text, seed):
    """(filled text, number of placeholders replaced); the same token always gets the same value in one text."""
    rng = random.Random(seed)
    chosen = {}
    n = [0]

    def pick(key, kind):
        if key not in chosen:
            v = _value(kind, rng)
            if v is None:
                return None
            chosen[key] = v
        n[0] += 1
        return chosen[key]

    def tok(m):
        raw = m.group(1)
        base = raw.lower()
        plural = base.startswith("generic_") and base.endswith("s")
        kind = base[:-1] if plural else base
        v = pick(kind, kind)
        return m.group(0) if v is None else (v + "s" if plural else v)

    def bracket(m):
        kind = " ".join(m.group(1).split()).lower()
        v = pick(kind, kind)
        return m.group(0) if v is None else v

    def asap(m):
        kind = m.group(1).lower()
        v = pick(f"{kind}{m.group(2)}", {"date": "date", "city": "city", "state": "state", "email": "email",
                                         "organization": "organization", "location": "location",
                                         "person": "person"}.get(kind, kind))
        return m.group(0) if v is None else v

    def generic(m):
        inner = m.group(1)
        low = inner.lower()
        kind = next((k for key, k in _SLOT if key in low), None)
        if kind is None:
            return m.group(0)
        v = pick(low, kind)
        return m.group(0) if v is None else v

    text = _TOKEN.sub(tok, text)
    text = _BRACKET.sub(bracket, text)
    text = _GENERIC.sub(generic, text)
    text = _ASAP.sub(asap, text)
    return text, n[0]
