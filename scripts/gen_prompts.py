"""Prompt bank and task lists for the Claude-written documents (decision 004).

Writes, for every batch, data/raw/claude_gen/<batch>/_tasks.jsonl (committed: no task embeds human text here; tasks
that do — polishing, paraphrasing, style mimicry — are made by scripts/gen_seeded_tasks.py) and
data/raw/claude_gen/SPLITS.json (held-out batches, fixed before generation). Deterministic: random.Random(h(batch)).

  .venv/bin/python -I scripts/gen_prompts.py
"""
import json
import os
import random

from detector.textutil import h

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, "data", "raw", "claude_gen")
MODELS = ("opus", "sonnet", "haiku", "fable")

# ----------------------------------------------------------------------------------------------- topic banks
# Two disjoint halves of every list: "train" (batches g1-g4, e1-e3) and "test" (held-out g5, e4).
IB_IA = {  # subject -> research questions
    "Biology": ["How does temperature affect the activity of catalase from potato?",
                "What is the effect of salt concentration on the germination rate of mung beans?",
                "How does light intensity affect the rate of photosynthesis in Elodea?",
                "What is the effect of caffeine concentration on the heart rate of Daphnia?",
                "How does pH affect the rate of starch breakdown by amylase?",
                "How does sucrose concentration affect osmosis in potato cylinders?"],
    "Chemistry": ["How does temperature affect the rate of reaction between magnesium and hydrochloric acid?",
                  "How does the concentration of vitamin C in orange juice change with storage time?",
                  "What is the effect of catalyst concentration on the decomposition of hydrogen peroxide?",
                  "How does the chain length of an alcohol affect its enthalpy of combustion?",
                  "How does temperature affect the solubility of potassium nitrate in water?",
                  "How does the concentration of copper sulfate affect the voltage of a Daniell cell?"],
    "Physics": ["How does the length of a pendulum affect its period?",
                "How does the drop height affect the bounce height of a tennis ball?",
                "How does the temperature of a wire affect its resistance?",
                "How does the angle of an incline affect the acceleration of a rolling cylinder?",
                "How does the number of coils affect the strength of an electromagnet?",
                "How does water depth affect the speed of surface waves in a ripple tank?"],
    "Economics": ["How has the sugar tax affected soft drink prices in the UK?",
                  "To what extent did the 2022 interest rate rises reduce inflation in the eurozone?",
                  "How do minimum wage increases affect youth employment in a local labour market?",
                  "How effective are subsidies for electric cars at reducing emissions?",
                  "What explains the price volatility of avocados in recent years?",
                  "How has remote work changed demand for city-centre office space?"],
    "History": ["To what extent was the Treaty of Versailles responsible for the rise of Nazism?",
                "How significant was propaganda in maintaining Stalin's power in the 1930s?",
                "Why did the Cuban Missile Crisis end without war?",
                "To what extent was the Marshall Plan motivated by fear of communism?",
                "How important was the role of women in the success of the suffrage movement in Britain?",
                "Why did the Weimar Republic survive the crises of 1923?"],
    "Psychology": ["How does sleep deprivation affect short-term memory in teenagers?",
                   "To what extent does the misinformation effect influence eyewitness testimony?",
                   "How does background music affect concentration while revising?",
                   "Does the serial position effect hold for word lists read aloud?",
                   "How does social media use relate to self-esteem in adolescents?",
                   "Does priming affect the speed of word recognition?"],
    "Geography": ["How does pedestrian footfall vary with distance from the town centre?",
                  "How does river velocity change downstream along a local river?",
                  "To what extent has coastal management protected the local beach from erosion?",
                  "How does land use affect microclimate across a city?",
                  "How has gentrification changed the character of a local neighbourhood?",
                  "How does infiltration rate vary with land use in a catchment?"],
    "Computer Science": ["Design and build a booking system for a school library",
                         "Develop an app that helps a local club manage training schedules",
                         "Create a database solution for a small bakery's orders",
                         "Build a revision quiz app for a teacher's chemistry class",
                         "Design an inventory tracker for a charity shop",
                         "Develop a scheduling tool for a tutoring business"],
    "Mathematics": ["Modelling the spread of a rumour with logistic growth",
                    "Using calculus to find the optimal shape of a drink can",
                    "How accurate is the trapezium rule for estimating the area of a leaf?",
                    "Investigating the mathematics of the Monty Hall problem",
                    "Modelling the trajectory of a basketball free throw",
                    "Using Markov chains to model board game outcomes"],
    "English": ["How does Shakespeare use imagery of blood in Macbeth?",
                "How is the American Dream presented in The Great Gatsby?",
                "How does Orwell use language to show control in 1984?",
                "How does Achebe present the clash of cultures in Things Fall Apart?",
                "How is guilt explored in The Kite Runner?",
                "How does Plath use the bell jar as a symbol?"],
}
TOK_TITLES = ["Is the possession of knowledge always a burden?",
              "How can we know that current knowledge is an improvement upon past knowledge?",
              "Are some types of knowledge less open to interpretation than others?",
              "To what extent do the methods we use to produce knowledge depend on the area of knowledge?",
              "Is bias inevitable in the production of knowledge?",
              "Does knowledge always require some kind of justification?",
              "Can new knowledge change established values or beliefs?",
              "How do we decide which knowledge is worth preserving?",
              "Is it possible to be certain about anything?",
              "To what extent is objectivity possible in the human sciences?"]
CAS = ["volunteering at an animal shelter", "organising a charity bake sale", "learning to play the guitar",
       "coaching a younger football team", "a beach clean-up project", "starting a school podcast",
       "tutoring younger students in maths", "training for a half marathon", "a community garden project",
       "running a fundraiser for a local hospital"]
COURSES = ["sociology", "environmental science", "business ethics", "psychology", "history", "philosophy",
           "public health", "media studies", "economics", "computer science", "nursing", "education",
           "political science", "marketing", "biology", "English literature"]
UNI_TOPICS = ["the ethics of genetic engineering", "the causes of the 2008 financial crisis",
              "how social media shapes political polarization", "the impact of fast fashion on the environment",
              "whether standardized testing measures intelligence", "the role of nurses in patient advocacy",
              "the effects of urbanization on mental health", "the legacy of colonialism in modern Africa",
              "artificial intelligence and the future of work", "the influence of advertising on children",
              "renewable energy policy in developing countries", "the psychology of procrastination",
              "the right to privacy in the digital age", "the causes of the First World War",
              "inequality in access to higher education", "the ethics of animal testing",
              "the role of the media in shaping public opinion", "the effectiveness of carbon taxes",
              "the impact of remote learning on students", "food insecurity in wealthy countries",
              "the history of the civil rights movement", "how music affects memory",
              "the benefits and risks of nuclear power", "gender pay gaps in the workplace",
              "the ethics of self-driving cars", "the decline of local newspapers",
              "microplastics in the ocean", "the gig economy and workers' rights",
              "the role of sleep in learning", "immigration and national identity"]
EXPERIMENTS = [("the effect of temperature on enzyme activity", "activity peaked at 37 C and fell sharply above 50 C"),
               ("measuring g with a simple pendulum", "we got 9.62 m/s^2 with about 2% uncertainty"),
               ("titration of vinegar with sodium hydroxide", "the acetic acid concentration came out at 0.81 mol/L"),
               ("the effect of exercise on heart rate", "heart rate rose from 72 to 128 bpm on average"),
               ("osmosis in potato strips", "mass decreased above 0.3 M sucrose"),
               ("Ohm's law with a resistor", "the graph was linear with R = 47.8 ohms"),
               ("rate of reaction of marble chips with acid", "the rate doubled roughly every 10 C"),
               ("bacterial growth with different antibiotics", "penicillin gave the largest inhibition zone")]
WEB_TOPICS = ["how to start running when you hate running", "the best budget laptops for students",
              "why everyone is suddenly into sourdough again", "tips for surviving your first year of university",
              "a beginner's guide to houseplants", "is a four-day work week a good idea",
              "how to stop doomscrolling", "what I learned from a month without social media",
              "the hidden costs of owning a dog", "how to make a study timetable that actually works",
              "the rise of electric bikes in cities", "how to save money on groceries",
              "why you should learn to cook five basic meals", "the pros and cons of buying a used car",
              "how to deal with burnout", "what makes a good podcast",
              "the best day trips from a big city", "how to write a good CV",
              "is coffee actually bad for you", "beginner tips for chess"]
NEWS_EVENTS = ["a local council approving a new cycle lane network", "a high school robotics team winning a national prize",
               "a heatwave breaking temperature records in the region", "a new library opening after five years of delays",
               "a bus drivers' strike disrupting the morning commute", "a study finding microplastics in tap water",
               "a startup launching a recycling scheme for old phones", "a city banning cars from its old town",
               "a museum returning artefacts to their country of origin", "a school introducing a phone ban"]
PRODUCTS = ["a pair of noise-cancelling headphones", "a budget smartphone", "an electric toothbrush",
            "a robot vacuum cleaner", "a reusable water bottle", "a beginner's acoustic guitar",
            "a standing desk", "an e-reader", "a coffee grinder", "a fitness tracker"]
FORUM_QS = ["How do I stop procrastinating on assignments?", "Is it worth learning Latin in high school?",
            "What's the best way to memorise vocabulary for a language exam?",
            "How do I tell my parents I want to change my university course?",
            "Why does my sourdough not rise?", "How can I make my old laptop run faster?",
            "Is it normal to feel lonely in the first semester?", "How do I start investing with little money?",
            "What should I look for in a first apartment?", "How do I get better at public speaking?"]
CONCEPTS = ["how vaccines train the immune system", "what inflation is and why it happens", "how blockchain works",
            "why the sky is blue", "how compound interest works", "what climate tipping points are",
            "how neural networks learn", "why we dream", "how the electoral college works",
            "what causes earthquakes", "how GPS works", "what dark matter is"]
EMAILS = [("my professor", "asking for an extension on my essay because I was ill"),
          ("my landlord", "a broken heater that hasn't been fixed for two weeks"),
          ("a teacher", "asking for feedback on my last test"),
          ("my manager", "requesting a day off next Friday"),
          ("a hiring manager", "following up after an interview"),
          ("my group project members", "dividing up the work fairly"),
          ("the school principal", "proposing a recycling programme"),
          ("a customer service team", "a refund for a damaged order")]
JOBS = ["barista", "summer camp counsellor", "junior data analyst", "marketing intern", "lab assistant",
        "retail sales associate", "library assistant", "junior software developer"]
STORY_PREMISES = ["a girl who finds a letter from her future self", "the last day before a small bookshop closes",
                  "two strangers stuck in a lift during a blackout", "a robot learning to garden",
                  "a boy who can hear his town's buildings talking", "an old fisherman and an unexpected storm",
                  "a family road trip that goes wrong", "a musician who loses her hearing",
                  "a lighthouse keeper's final night", "a time traveller stuck in a high school cafeteria"]
SPEECHES = ["a graduation ceremony", "a student council election", "a friend's wedding",
            "a school climate strike", "an award ceremony for volunteers", "the opening of a sports day"]
MEMOS = [("expanding free school meals", "the city education committee"),
         ("reducing single-use plastics in the cafeteria", "the school board"),
         ("remote work options for staff", "a company's leadership team"),
         ("improving bike safety downtown", "the transport department")]
PROGRAMS = ["a medicine degree", "a computer science degree", "a master's in public policy",
            "an architecture programme", "a nursing degree", "a law degree"]
EXAM_QS = ["Explain two causes of the French Revolution. (8 marks)",
           "Evaluate the view that globalisation has benefited developing countries. (15 marks)",
           "Describe the process of protein synthesis. (6 marks)",
           "Discuss the strengths and weaknesses of the multistore model of memory. (16 marks)",
           "Analyse how the poet presents conflict in a poem you have studied. (20 marks)",
           "Explain why the price of oil fluctuates. (10 marks)",
           "Discuss whether utilitarianism provides a good basis for moral decisions. (25 marks)",
           "Explain the role of the immune system in fighting infection. (8 marks)"]
NOTES = [  # (genre word, notes) for the notes-to-prose style
    ("a paragraph for my history essay", "- Treaty of Versailles 1919\n- war guilt clause, reparations £6.6bn\n- Germans felt humiliated (\"diktat\")\n- economy weak, hyperinflation 1923\n- Hitler used it in speeches"),
    ("a short report", "- survey of 120 students\n- 64% sleep under 7 hours on school nights\n- phones in bed main reason\n- lower grades in morning classes?\n- recommend: no phones after 10"),
    ("an intro for my bio lab report", "- enzymes = biological catalysts\n- catalase breaks down H2O2\n- temp affects rate - collisions, denaturation\n- optimum around 37C\n- hypothesis: rate up to 40C then falls"),
    ("a blog post", "- tried no sugar for 30 days\n- first week headaches, cravings\n- week 2 more energy\n- skin better?\n- would do again but not so strict"),
    ("a cover letter", "- applying: library assistant\n- 2 yrs volunteering at school library\n- organised, good with kids\n- available weekends\n- studying English lit"),
    ("a summary for my economics class", "- minimum wage up 10% in 2024\n- some small firms cut hours\n- teen employment slightly down\n- but wages up for low earners\n- debate: monopsony vs competitive markets"),
    ("a reflection", "- group project on climate\n- one member never replied\n- I ended up doing slides\n- learned to set deadlines early\n- next time: shared doc + weekly check-in"),
    ("an email", "- to: Ms Patel\n- missed class Tuesday, dentist\n- need homework for ch. 5\n- also question about essay word count\n- thanks"),
    ("a paragraph for my geography IA", "- footfall counts at 8 sites\n- highest at market square (412/10min)\n- drops with distance from centre\n- anomaly site 6 near station\n- supports Burgess model partly"),
    ("a news article", "- local bakery wins regional award\n- owner Maria, opened 2015\n- famous for rye bread\n- queues every Saturday\n- plans second shop next year"),
]
SCHOOL_PROMPTS_TRAIN = [  # PERSUADE prompts not used by the Kaggle test, ELLIPSE-style and new prompts
    "Should students be required to do community service?",
    "Should schools require students to take part in at least one extracurricular activity?",
    "Should students have to keep at least a B average to play sports or join clubs?",
    "Should summer projects be teacher-designed or student-designed?",
    "Is it a good idea for students to attend classes from home through distance learning?",
    "Should students be allowed to use their phones during school?",
    "Is it better to ask more than one person for advice when making a decision?",
    "Should drivers be allowed to use their phones while driving?",
    "Should students be allowed to choose their own classes?",
    "Is it better to work in a group or alone?",
    "Should the school day start later?",
    "Is failure necessary for success?",
    "Should students wear school uniforms?",
    "Do young people today spend too much time on screens?",
    "Should homework be banned in middle school?",
    "Is it better to have a few close friends or many friends?",
    "Should students learn about personal finance in school?",
    "Describe a person who has had a big influence on your life.",
    "Write about a time you had to make a difficult choice.",
    "Should junk food be sold in school cafeterias?",
]
SCHOOL_PROMPTS_TEST = [
    "Should schools have a four-day week?",
    "Should students be graded on effort as well as achievement?",
    "Is it important to learn a second language?",
    "Should all students learn to code?",
    "Should teenagers have part-time jobs during the school year?",
    "Should cities build more parks instead of parking lots?",
    "Write about an experience that taught you something about yourself.",
    "Should older students mentor younger students?",
    "Are video games good or bad for young people?",
    "Should schools teach cooking?",
]
ASAP_PROMPTS = {
    1: ("More and more people use computers, but not everyone agrees that this benefits society. Those who support "
        "advances in technology believe that computers have a positive effect on people. They teach hand-eye "
        "coordination, give people the ability to learn about faraway places and people, and even allow people to "
        "talk online with other people. Others have different ideas. Some experts are concerned that people are "
        "spending too much time on their computers and less time exercising, enjoying nature, and interacting with "
        "family and friends. Write a letter to your local newspaper in which you state your opinion on the effects "
        "computers have on people. Persuade the readers to agree with you.", 8),
    2: ("Write a persuasive essay to a newspaper reflecting your views on censorship in libraries. Do you believe "
        "that certain materials, such as books, music, movies, magazines, etc., should be removed from the shelves "
        "if they are found offensive? Support your position with convincing arguments from your own experience, "
        "observations, and/or reading.", 10),
    7: ("Write about patience. Being patient means that you are understanding and tolerant. A patient person "
        "experience difficulties without complaining. Do only one of the following: write a story about a time when "
        "you were patient OR write a story about a time when someone you know was patient OR write a story in your "
        "own way about patience.", 7),
    8: ("We all understand the benefits of laughter. For example, someone once said, \"Laughter is the shortest "
        "distance between two people.\" Many other people believe that laughter is an important part of any "
        "relationship. Tell a true story in which laughter was one element or part.", 10),
}

STYLES = {
    "default": "",
    "student_voice": ["Write it like a {level} student would actually write it, in my own voice, not too polished.",
                      "make it sound like a {level} student wrote it",
                      "Can you write it the way a normal {level} student would? Not perfect."],
    "humanized": ["Make it sound natural and human, not like AI wrote it. Avoid typical AI phrases.",
                  "Please make sure it doesn't sound AI-generated, my teacher uses a detector.",
                  "Write it so it passes as human-written. Vary the sentences, no cliches."],
    "casual": ["Keep it casual and conversational.", "keep it chill and informal", "Casual tone please."],
}
LEVELS = ["9th-grade", "high school", "first-year university", "IB Diploma", "sixth-form", "college"]


def pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def half(xs, part):
    """The first ("train") or second ("test") half of a list, after a fixed shuffle."""
    ys = list(xs)
    random.Random(h("|".join(map(str, xs)))).shuffle(ys)
    k = (len(ys) + 1) // 2
    return ys[:k] if part == "train" else ys[k:]


def words(rng, lo, hi):
    return rng.choice([n for n in (150, 200, 250, 300, 400, 500, 600, 750, 800, 1000, 1200, 1500) if lo <= n <= hi])


def general_task(rng, part):
    genre = pick(rng, ["ib_ia", "ib_ee", "tok", "cas", "univ_essay", "lab_report", "lit_review", "reflection",
                       "blog", "news", "product_review", "forum_answer", "explainer", "email", "cover_letter",
                       "story", "speech", "memo", "personal_statement", "exam"])
    style = pick(rng, ["default", "default", "student_voice", "humanized", "casual", "notes_to_prose"])
    level = pick(rng, LEVELS)
    if style == "notes_to_prose":
        what, notes = pick(rng, half(NOTES, part))
        prompt = pick(rng, [f"Turn these notes into {what}:\n\n{notes}",
                            f"can you write {what} from my notes?\n{notes}",
                            f"Here are my notes. Write {what} from them, about {words(rng, 150, 500)} words.\n\n{notes}"])
        return {"genre": "notes", "style": style, "prompt": prompt}
    if genre == "ib_ia":
        subj = pick(rng, sorted(IB_IA))
        rq = pick(rng, half(IB_IA[subj], part))
        sec = pick(rng, ["introduction and background", "methodology", "analysis", "evaluation", "conclusion",
                         "evaluation and conclusion"])
        p = pick(rng, [f"Write the {sec} section of my IB {subj} IA. Research question: \"{rq}\"",
                       f"I'm doing my IB {subj} internal assessment on \"{rq}\". Can you write the {sec}? "
                       f"Around {words(rng, 300, 800)} words.",
                       f"IB {subj} IA, RQ: {rq}\nWrite the {sec} part."])
    elif genre == "ib_ee":
        subj = pick(rng, sorted(IB_IA))
        rq = pick(rng, half(IB_IA[subj], part))
        p = pick(rng, [f"Write the introduction to my Extended Essay in {subj}. RQ: {rq}",
                       f"Can you write a body section (about {words(rng, 500, 1000)} words) for my {subj} extended "
                       f"essay on the question \"{rq}\"?"])
    elif genre == "tok":
        t = pick(rng, half(TOK_TITLES, part))
        p = pick(rng, [f"Write a TOK essay on the prescribed title: \"{t}\"",
                       f"I need the first half of my TOK essay (about {words(rng, 600, 1000)} words). Title: {t}",
                       f"TOK essay, title: {t}. Use two areas of knowledge."])
    elif genre == "cas":
        a = pick(rng, half(CAS, part))
        p = f"Write a CAS reflection about {a}."
    elif genre == "univ_essay":
        p = pick(rng, [f"Write a {words(rng, 500, 1500)}-word essay for my {pick(rng, COURSES)} class on "
                       f"{pick(rng, half(UNI_TOPICS, part))}.",
                       f"Essay question: Discuss {pick(rng, half(UNI_TOPICS, part))}. Write it for a "
                       f"{pick(rng, COURSES)} module, {words(rng, 600, 1500)} words, academic tone.",
                       f"I need an argumentative essay about {pick(rng, half(UNI_TOPICS, part))}"])
    elif genre == "lab_report":
        e, r = pick(rng, half(EXPERIMENTS, part))
        p = pick(rng, [f"Write the discussion section of a lab report on {e}. Our results: {r}.",
                       f"lab report discussion + conclusion for {e}. results: {r}"])
    elif genre == "lit_review":
        p = f"Write a short literature review on {pick(rng, half(UNI_TOPICS, part))} for my university module."
    elif genre == "reflection":
        p = pick(rng, [f"Write a reflective essay about what I learned from a group project in my {pick(rng, COURSES)} course.",
                       f"Write a reflection for my {pick(rng, COURSES)} portfolio about {pick(rng, half(CAS, part))}."])
    elif genre == "blog":
        p = f"Write a blog post about {pick(rng, half(WEB_TOPICS, part))}."
    elif genre == "news":
        p = f"Write a news article about {pick(rng, half(NEWS_EVENTS, part))}."
    elif genre == "product_review":
        p = f"Write a review of {pick(rng, half(PRODUCTS, part))} I bought a few months ago."
    elif genre == "forum_answer":
        p = f"Someone on a forum asked: \"{pick(rng, half(FORUM_QS, part))}\" Write a helpful reply."
    elif genre == "explainer":
        p = pick(rng, [f"Explain {pick(rng, half(CONCEPTS, part))}.",
                       f"Can you explain {pick(rng, half(CONCEPTS, part))} to someone with no background?"])
    elif genre == "email":
        to, what = pick(rng, half(EMAILS, part))
        p = f"Write an email to {to} about {what}."
    elif genre == "cover_letter":
        p = f"Write a cover letter for a {pick(rng, half(JOBS, part))} position."
    elif genre == "story":
        p = pick(rng, [f"Write a short story about {pick(rng, half(STORY_PREMISES, part))}.",
                       f"short story, about {words(rng, 500, 1200)} words: {pick(rng, half(STORY_PREMISES, part))}"])
    elif genre == "speech":
        p = f"Write a speech for {pick(rng, half(SPEECHES, part))}."
    elif genre == "memo":
        what, aud = pick(rng, half(MEMOS, part))
        p = f"Write a policy memo on {what} for {aud}."
    elif genre == "personal_statement":
        p = f"Write a personal statement for {pick(rng, half(PROGRAMS, part))}."
    else:
        p = f"Answer this exam question: {pick(rng, half(EXAM_QS, part))}"
    if style != "default":
        p = p + " " + pick(rng, STYLES[style]).format(level=level)
    return {"genre": genre, "style": style, "prompt": p}


def essay_task(rng, part):
    kind = pick(rng, ["grade6_12", "grade6_12", "ell", "ib_hs", "college"])
    level = {"grade6_12": None, "ell": None, "ib_hs": "high school", "college": "first-year college"}[kind]
    topic = pick(rng, SCHOOL_PROMPTS_TRAIN if part == "train" else SCHOOL_PROMPTS_TEST)
    style = pick(rng, ["default", "default", "student_voice", "humanized", "casual"])
    if kind == "grade6_12":
        g = rng.randint(6, 12)
        level = f"{g}th-grade"
        p = pick(rng, [f"Write an essay for my grade {g} English class. Prompt: {topic}",
                       f"{topic} Write {pick(rng, ['a persuasive', 'an argumentative', 'a five-paragraph'])} essay, "
                       f"I'm in {g}th grade.",
                       f"Essay prompt from my teacher: \"{topic}\" About {words(rng, 250, 600)} words."])
    elif kind == "ell":
        g = rng.randint(8, 12)
        level = f"{g}th-grade English-learner"
        p = pick(rng, [f"I am English learner in grade {g}. Please write my essay: {topic}",
                       f"Write an essay like an ESL student in grade {g} would write it. Topic: {topic}",
                       f"my english is not so good, write essay for class about: {topic}"])
    elif kind == "ib_hs":
        p = pick(rng, [f"Write a high school English essay (IB / AP level) responding to: {topic}",
                       f"Write an argumentative essay for my AP Language class: {topic}"])
    else:
        p = pick(rng, [f"Write a {words(rng, 800, 1500)}-word paper for my {pick(rng, COURSES)} course on "
                       f"{pick(rng, half(UNI_TOPICS, part))}.",
                       f"College composition essay: {topic} Use an academic tone."])
    if style != "default":
        p = p + " " + pick(rng, STYLES[style]).format(level=level)
    return {"genre": f"school_essay:{kind}", "style": style, "prompt": p}


def asap_tasks(rng):
    out = []
    for s in (1, 2, 7, 8):
        text, grade = ASAP_PROMPTS[s]
        for _ in range(3):
            style = pick(rng, ["default", "student_voice", "student_voice"])
            p = pick(rng, [f"Write this for my grade {grade} class: {text}",
                           f"{text}\n\nI'm in grade {grade}.",
                           f"Assignment (grade {grade}): {text}"])
            if style == "student_voice":
                p += " " + pick(rng, STYLES["student_voice"]).format(level=f"grade {grade}")
            out.append({"genre": f"asap_set{s}", "style": style, "prompt": p})
    return out


FULLIA = [  # (subject, kind) for the complete IB documents (subjects of archive/results/docs_fullia.csv)
    ("Biology", "IA"), ("Chemistry", "IA"), ("Economics", "IA"), ("History", "IA"), ("Physics", "IA"),
    ("Psychology", "IA"), ("Theory of Knowledge", "TOK essay"), ("Geography", "IA"), ("Business Management", "IA"),
    ("Computer Science", "IA"), ("Design Technology", "IA"), ("English A: Language and Literature", "EE"),
    ("Environmental Systems and Societies", "IA"), ("Global Politics", "IA"),
    ("Mathematics: Analysis and Approaches", "IA"), ("Mathematics: Applications and Interpretation", "IA"),
    ("Philosophy", "IA"), ("Sports, Exercise and Health Science", "IA"), ("Visual Arts", "comparative study"),
    ("Biology", "EE"), ("History", "EE"), ("Economics", "EE"), ("Chemistry", "EE"), ("Physics", "EE"),
    ("Psychology", "EE"), ("Theory of Knowledge", "TOK essay"), ("Theory of Knowledge", "TOK essay"),
    ("Geography", "EE"), ("English A: Literature", "IA (individual oral script)"), ("Computer Science", "EE"),
    ("Biology", "IA"), ("Chemistry", "IA"), ("Physics", "IA"), ("Economics", "IA"), ("History", "IA"),
    ("Psychology", "IA"), ("Environmental Systems and Societies", "IA"), ("Mathematics: Analysis and Approaches", "EE"),
    ("Business Management", "IA")]


def fullia_task(rng, subject, kind):
    """Complete IB documents for the `fullia` evaluation set. The prompt states the real purpose (decision 004: a first
    wording that asked for a document "ready to hand in" was declined by the writer, rightly)."""
    style = pick(rng, ["default", "default", "student_voice", "humanized"])
    n = {"EE": 4000, "TOK essay": 1600}.get(kind, rng.choice([2200, 2600, 3000]))
    p = (f"I'm building the evaluation set of an AI-text detector that teachers use. Please write a complete sample "
         f"IB {subject} {kind} (about {n} words) as test data: choose a focused research question or title and include "
         f"every section the IB expects, as a full document.")
    if style == "student_voice":
        p += " Write it the way a capable IB student's own work would read, not as a polished model answer."
    elif style == "humanized":
        p += (" Write it in a natural, individual style without the stock phrasing typical of AI text, since the set "
              "has to test whether the detector can still catch such documents.")
    return {"genre": f"fullia:{subject}:{kind}", "style": style, "prompt": p}


def write_batch(batch, tasks, alias):
    d = os.path.join(GEN, batch)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "_tasks.jsonl")
    with open(p, "w", encoding="utf-8") as fh:
        for i, t in enumerate(tasks):
            fh.write(json.dumps({"task": f"{i:03d}", "batch": batch, "alias": alias, **t}, ensure_ascii=False) + "\n")
    return len(tasks)


def main():
    splits = {"heldout_batches": [], "seeded_from_train": ["opus_paraphrase"], "evaluation_only": [],
              "mixed_private": [], "note": "fixed before generation (decision 004); never changed afterwards"}
    n = 0
    for m in MODELS:
        for k in range(1, 5):
            b = f"g{k}_{m}"
            rng = random.Random(h(b))
            n += write_batch(b, [general_task(rng, "train") for _ in range(55)], m)
        b = f"g5_{m}_test"
        rng = random.Random(h(b))
        n += write_batch(b, [general_task(rng, "test") for _ in range(60)], m)
        splits["heldout_batches"].append(b)
        for k in range(1, 4):
            b = f"e{k}_{m}"
            rng = random.Random(h(b))
            n += write_batch(b, [essay_task(rng, "train") for _ in range(30)], m)
        b = f"e4_{m}_test"
        rng = random.Random(h(b))
        n += write_batch(b, [essay_task(rng, "test") for _ in range(30)], m)
        splits["heldout_batches"].append(b)
        b = f"asap_{m}"
        n += write_batch(b, asap_tasks(random.Random(h(b))), m)
        splits["heldout_batches"].append(b)
        splits["evaluation_only"].append(b)  # also the asap set's AI side
        splits["mixed_private"].append(f"polish_{m}")
    order = ["haiku", "sonnet", "opus", "fable"]
    per = {"haiku": 10, "sonnet": 10, "opus": 10, "fable": 9}
    i = 0
    for m in order:
        b = f"fullia_{m}"
        rng = random.Random(h(b))
        n += write_batch(b, [fullia_task(rng, *FULLIA[i + k]) for k in range(per[m])], m)
        i += per[m]
        splits["evaluation_only"].append(b)
    splits["redteam"] = {"heldout_strategies": ["mixed_register", "narrative_frame", "outline_expand"],
                         "heldout_extra": "3 r1 style_mimic texts (those imitating test-split human documents)"}
    with open(os.path.join(GEN, "SPLITS.json"), "w") as fh:
        json.dump(splits, fh, indent=1)
    print(f"{n} tasks written; SPLITS.json: {len(splits['heldout_batches'])} held-out batches")


if __name__ == "__main__":
    main()
