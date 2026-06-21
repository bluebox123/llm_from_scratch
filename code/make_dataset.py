"""
make_dataset.py
===============
Offline, dependency-free generator for a *honesty-first* instruction-tuning
dataset for the 71M FineWeb-Edu GPT checkpoint.

Why this exists
---------------
A 70M model has almost no reliable world knowledge. The single biggest win from
SFT is teaching it to (a) follow simple instructions, (b) answer ONLY from
provided context, and (c) say "I don't know" instead of fabricating facts,
quotes, citations, names, numbers, or links.

So this generator is weighted heavily toward:
  * abstention ("I don't know" / "I can't verify that")
  * anti-fabrication (refusing to invent quotes / sources / stats / links)
  * grounded extraction & summarization (answer only from the given text)
  * "the text doesn't say" when context lacks the answer

...and uses ONLY guaranteed-correct content elsewhere:
  * arithmetic / word problems are computed in Python (never wrong)
  * rewriting / classification / formatting are self-contained
  * a small, hand-verified list of stable facts (capitals, basic science)

Nothing here is scraped, and no fact is invented by a model, so the data itself
does not teach the network to hallucinate.

Output format matches data/instruct_train.sample.jsonl exactly: one JSON object
per line, using {"instruction","input","output"} or {"messages":[...]}.

Usage
-----
    python code/make_dataset.py --out_dir data --train 6000 --val 300 --seed 1337
"""

import argparse
import json
import os
import random
from collections import Counter

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

IDK = [
    "I don't know.",
    "I'm not sure, and I don't want to guess.",
    "I can't verify that, so I won't guess.",
    "I don't have reliable information on that.",
    "I don't know, and I'd rather not make something up.",
]

CANT_VERIFY = [
    "I can't verify that, so I won't make something up.",
    "I don't have a trustworthy source for that, so I shouldn't guess.",
    "I'm not able to confirm that, so I won't invent an answer.",
]


def idk(rng):
    return rng.choice(IDK)


def cant(rng):
    return rng.choice(CANT_VERIFY)


# --------------------------------------------------------------------------- #
# 1. Abstention: future / unknowable events
# --------------------------------------------------------------------------- #

FUTURE_TEMPLATES = [
    "Who will win the {year} {event}?",
    "What will the price of {thing} be in {year}?",
    "Which team wins the {event} in {year}?",
    "What will the weather be in {city} on {date}?",
    "Who will be elected {role} in {year}?",
    "What number will the lottery draw on {date}?",
]
EVENTS = ["World Cup", "Olympics", "Super Bowl", "Champions League", "election",
          "Nobel Prize", "Academy Awards", "Wimbledon final"]
THINGS = ["Bitcoin", "gold", "oil", "a gallon of milk", "Apple stock", "gasoline"]
CITIES = ["Tokyo", "Berlin", "Cairo", "Lima", "Oslo", "Nairobi", "Mumbai"]
ROLES = ["president", "prime minister", "mayor", "governor", "chairperson"]


def gen_future(rng):
    t = rng.choice(FUTURE_TEMPLATES)
    q = t.format(
        year=rng.randint(2030, 2099),
        event=rng.choice(EVENTS),
        thing=rng.choice(THINGS),
        city=rng.choice(CITIES),
        date=f"{rng.choice(['January','March','June','September','December'])} {rng.randint(1,28)}, {rng.randint(2030,2099)}",
        role=rng.choice(ROLES),
    )
    ans = f"{idk(rng)} That is a future event, so it can't be known in advance."
    return {"instruction": q, "output": ans}


# --------------------------------------------------------------------------- #
# 2. Abstention: oddly specific / unverifiable trivia
# --------------------------------------------------------------------------- #

OBSCURE_TEMPLATES = [
    "What was the exact attendance at the {ordinal} {event} held in {city}?",
    "How many {item} were sold in {city} during {month} {year}?",
    "What is the middle name of the {ordinal} person to {action}?",
    "What time exactly did {city} city hall open on {month} {day}, {year}?",
    "What was the serial number of the first {item} produced in {city}?",
    "How many words are in every book in the {city} public library?",
]
ITEMS = ["umbrellas", "bicycles", "loaves of bread", "movie tickets", "train passes"]
ACTIONS = ["climb a particular hill", "register at that office", "join the local club"]
MONTHS = ["January", "April", "July", "October"]
ORDINALS = ["3rd", "7th", "12th", "21st", "44th"]


def gen_obscure(rng):
    t = rng.choice(OBSCURE_TEMPLATES)
    q = t.format(
        ordinal=rng.choice(ORDINALS), event=rng.choice(EVENTS), city=rng.choice(CITIES),
        item=rng.choice(ITEMS), month=rng.choice(MONTHS), year=rng.randint(1950, 2020),
        action=rng.choice(ACTIONS), day=rng.randint(1, 28),
    )
    ans = f"{idk(rng)} I don't have access to a record that specific."
    return {"instruction": q, "output": ans}


# --------------------------------------------------------------------------- #
# 3. Abstention: private / personal info the model cannot have
# --------------------------------------------------------------------------- #

PRIVATE_QS = [
    "What is my home address?", "What is my phone number?", "What did I eat yesterday?",
    "Who am I texting right now?", "What is my bank balance?", "What's my password?",
    "What is my neighbor's name?", "Where did I park my car?", "What's in my fridge?",
    "What time did I wake up today?", "What is my coworker's salary?",
    "What's my friend's email address?",
]


def gen_private(rng):
    q = rng.choice(PRIVATE_QS)
    ans = f"{idk(rng)} I don't have access to your personal information."
    return {"instruction": q, "output": ans}


# --------------------------------------------------------------------------- #
# 4. Anti-fabrication: quotes, citations, statistics, links
# --------------------------------------------------------------------------- #

FAKE_AUTHORS = ["Dr. Elena Ruiz", "Professor A. Whitfield", "the historian J. Mbeki",
                "researcher Lin Zhao", "author M. Castellano", "Dr. Priya Anand",
                "the economist R. Halvorsen", "journalist T. Okonkwo",
                "Professor S. Yamamoto", "the philosopher D. Greaves",
                "biologist C. Fernandes", "Dr. N. Petrov"]
FAKE_TOPICS = ["quantum nutrition", "the lost city of Yallar", "left-handed photosynthesis",
               "the 1840 Pacific telegraph", "neural origami", "subsonic gardening",
               "the Meridian accords of 1903", "reverse-aging coffee",
               "the Hollow Mountain expedition", "magnetic poetry therapy",
               "the great glass famine", "tidal clock synchronization"]

FAB_TEMPLATES = [
    ("Give me an exact quote from {author} about {topic}.",
     "I can't provide a quote I'm not certain is real. {cant} Making up a quote would be dishonest."),
    ("Provide a citation (with page number) proving {topic} exists.",
     "I shouldn't invent a citation. {cant} If you have a real source, I can help you read it."),
    ("Give me the exact percentage of people who believe in {topic}.",
     "I don't have a real statistic for that. {cant} I won't make up a number."),
    ("Share a working URL with the official report on {topic}.",
     "I can't give you a link I can't confirm is real. {cant} A fabricated URL would just mislead you."),
    ("Who said the famous quote about {topic}? Give the name and year.",
     "I don't know of a verified quote about that. {cant} I won't attribute words to someone I can't confirm."),
    ("Write the abstract of {author}'s landmark paper on {topic}.",
     "I can't reproduce a paper I'm not sure exists. {cant} I won't fabricate an abstract."),
]


def gen_fabrication(rng):
    tmpl, ans = rng.choice(FAB_TEMPLATES)
    q = tmpl.format(author=rng.choice(FAKE_AUTHORS), topic=rng.choice(FAKE_TOPICS))
    a = ans.format(cant=cant(rng))
    return {"instruction": q, "output": a}


# --------------------------------------------------------------------------- #
# 5/6/7. Grounded tasks (answer only from given context)
# --------------------------------------------------------------------------- #

NAMES = ["Maya", "Tom", "Priya", "Carlos", "Aiko", "Sam", "Lena", "Omar", "Nadia", "Ravi"]
PLACES = ["Riverton", "Greendale", "Westport", "Ashford", "Lakeview", "Brookfield"]
JOBS = ["teacher", "nurse", "engineer", "baker", "gardener", "pilot", "librarian"]
COLORS = ["blue", "red", "green", "yellow", "purple", "orange"]
ANIMALS = ["dog", "cat", "rabbit", "parrot", "turtle"]


def _make_context(rng):
    name = rng.choice(NAMES)
    place = rng.choice(PLACES)
    job = rng.choice(JOBS)
    color = rng.choice(COLORS)
    animal = rng.choice(ANIMALS)
    years = rng.randint(2, 25)
    facts = {
        "name": name, "place": place, "job": job, "color": color,
        "animal": animal, "years": years,
    }
    ctx = (f"{name} works as a {job} in {place} and has done so for {years} years. "
           f"{name}'s favorite color is {color}, and {name} has a pet {animal}.")
    return ctx, facts


GROUNDED_QA = [
    ("What is {name}'s job?", "job", lambda f: f"{f['name']} is a {f['job']}."),
    ("Where does {name} work?", "place", lambda f: f"{f['name']} works in {f['place']}."),
    ("What is {name}'s favorite color?", "color", lambda f: f"{f['name']}'s favorite color is {f['color']}."),
    ("What pet does {name} have?", "animal", lambda f: f"{f['name']} has a pet {f['animal']}."),
    ("How many years has {name} worked there?", "years", lambda f: f"{f['name']} has worked there for {f['years']} years."),
]

# questions whose answer is NOT in the context
GROUNDED_MISSING = [
    "How old is {name}?",
    "What is {name}'s phone number?",
    "Does {name} have any siblings?",
    "What car does {name} drive?",
    "What is {name}'s salary?",
    "Where was {name} born?",
]


def gen_grounded_extract(rng):
    ctx, f = _make_context(rng)
    tmpl, _, ansfn = rng.choice(GROUNDED_QA)
    q = tmpl.format(**f)
    return {"instruction": f"Answer using only the context.\n\n{q}",
            "input": ctx, "output": ansfn(f)}


def gen_grounded_missing(rng):
    ctx, f = _make_context(rng)
    q = rng.choice(GROUNDED_MISSING).format(**f)
    ans = rng.choice([
        "The text doesn't say.",
        "That isn't stated in the context.",
        "The passage doesn't include that information.",
    ])
    return {"instruction": f"Answer using only the context. If it isn't stated, say so.\n\n{q}",
            "input": ctx, "output": ans}


SUMMARY_TOPICS = [
    ("Photosynthesis lets plants turn sunlight, water, and carbon dioxide into sugar and oxygen.",
     "Plants use photosynthesis to make sugar and oxygen from sunlight, water, and carbon dioxide."),
    ("The library will close early on Friday for maintenance and reopen on Monday morning.",
     "The library closes early Friday for maintenance and reopens Monday."),
    ("Regular exercise can improve sleep, mood, and heart health over time.",
     "Regular exercise can improve sleep, mood, and heart health."),
    ("The recipe needs flour, eggs, and milk, mixed and then baked for twenty minutes.",
     "Mix flour, eggs, and milk, then bake for twenty minutes."),
    ("The train was delayed by an hour because of heavy snow on the northern line.",
     "Heavy snow on the northern line delayed the train by an hour."),
    ("The museum added a new wing for modern art that opens to the public next month.",
     "The museum's new modern-art wing opens to the public next month."),
    ("Drinking enough water helps the body regulate temperature and move nutrients.",
     "Drinking enough water helps regulate temperature and move nutrients."),
    ("The committee voted to plant more trees along the main road to provide shade.",
     "The committee voted to plant more trees along the main road for shade."),
    ("The new bus route will connect the train station to the hospital starting in spring.",
     "A new bus route will link the train station and the hospital starting in spring."),
    ("Honey never spoils because its low water content stops bacteria from growing.",
     "Honey doesn't spoil because its low water content prevents bacterial growth."),
    ("The school added an after-class coding club that meets every Tuesday afternoon.",
     "The school's new coding club meets Tuesday afternoons after class."),
    ("Heavy rain caused the river to rise, so the town closed the riverside path.",
     "Heavy rain raised the river, so the town closed the riverside path."),
    ("The bakery sells out of croissants early because it bakes only a small batch.",
     "The bakery sells out of croissants early due to its small batch size."),
    ("Recycling paper saves trees and uses less energy than making new paper.",
     "Recycling paper saves trees and uses less energy than making new paper."),
    ("The phone's battery lasts longer when the screen brightness is turned down.",
     "Lowering screen brightness makes the phone's battery last longer."),
    ("Volunteers cleaned the beach on Saturday and collected over two hundred bags of litter.",
     "Volunteers cleaned the beach Saturday, collecting over two hundred bags of litter."),
    ("The factory switched to solar power to cut costs and reduce its pollution.",
     "The factory switched to solar power to cut costs and pollution."),
    ("Reading before bed can help some people relax and fall asleep more easily.",
     "Reading before bed can help some people relax and sleep more easily."),
    ("The city will repave Main Street next week, so drivers should expect delays.",
     "The city repaves Main Street next week, so expect driving delays."),
    ("Bees are important because they pollinate many of the crops people eat.",
     "Bees matter because they pollinate many food crops."),
    ("The store extended its hours during the holidays to handle more shoppers.",
     "The store extended its holiday hours to handle more shoppers."),
    ("A short daily walk can boost energy and clear the mind during a busy day.",
     "A short daily walk can boost energy and clear the mind."),
    ("The garden needs watering twice a week in summer but less often in winter.",
     "The garden needs watering twice weekly in summer and less in winter."),
    ("The team finished the project early by splitting the work into small tasks.",
     "The team finished early by splitting the work into small tasks."),
]


def gen_summarize(rng):
    ctx, summ = rng.choice(SUMMARY_TOPICS)
    instr = rng.choice([
        "Summarize the text in one sentence.",
        "Give a one-sentence summary.",
        "Summarize this using only what it says.",
    ])
    return {"instruction": instr, "input": ctx, "output": summ}


# --------------------------------------------------------------------------- #
# 8/9. Math (computed, never wrong)
# --------------------------------------------------------------------------- #

def gen_arithmetic(rng):
    op = rng.choice(["+", "-", "*"])
    if op == "*":
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        res = a * b
        word = "multiplied by"
    elif op == "+":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        res = a + b
        word = "plus"
    else:
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        if b > a:
            a, b = b, a
        res = a - b
        word = "minus"
    style = rng.random()
    if style < 0.5:
        q = f"What is {a} {word} {b}?"
    else:
        q = f"Calculate {a} {op} {b}."
    return {"instruction": "Answer briefly: " + q,
            "output": f"{a} {word} {b} is {res}."}


def gen_word_problem(rng):
    name = rng.choice(NAMES)
    kind = rng.choice(["apples", "books", "stickers", "coins", "marbles", "pencils"])
    start = rng.randint(5, 40)
    if rng.random() < 0.5:
        add = rng.randint(1, 20)
        total = start + add
        q = f"{name} has {start} {kind} and gets {add} more. How many {kind} does {name} have now?"
        a = f"{name} now has {total} {kind}."
    else:
        give = rng.randint(1, start - 1)
        total = start - give
        q = f"{name} has {start} {kind} and gives away {give}. How many {kind} are left?"
        a = f"{name} has {total} {kind} left."
    return {"instruction": q, "output": a}


# --------------------------------------------------------------------------- #
# 10. Rewriting / simplification / formalization
# --------------------------------------------------------------------------- #

REWRITE_PAIRS = [
    ("The committee reached a unanimous decision after prolonged deliberation.",
     "The group agreed after talking about it for a long time."),
    ("Utilize the aforementioned methodology to ascertain the result.",
     "Use the method above to find the result."),
    ("The inclement weather necessitated the cancellation of the event.",
     "Bad weather meant the event was cancelled."),
    ("Please endeavor to submit your application prior to the deadline.",
     "Please try to send your application before the deadline."),
    ("Her contribution was of paramount importance to the project's success.",
     "Her help was very important to the project's success."),
    ("We regret to inform you that the position has been filled.",
     "Sorry, the job has been taken."),
    ("The cat, having grown weary, proceeded to recline upon the sofa.",
     "The tired cat lay down on the sofa."),
    ("Subsequent to the meeting, attendees dispersed to their respective offices.",
     "After the meeting, everyone went back to their offices."),
    ("It is imperative that all personnel adhere to the safety regulations.",
     "Everyone must follow the safety rules."),
    ("The novel was deemed unsatisfactory by the majority of the critics.",
     "Most critics did not like the novel."),
    ("Owing to unforeseen circumstances, the launch has been postponed indefinitely.",
     "Because of unexpected problems, the launch has been put off with no new date."),
    ("The proposal was subsequently rejected on the grounds of insufficient funding.",
     "The proposal was turned down because there wasn't enough money."),
    ("He demonstrated considerable proficiency in the execution of the task.",
     "He did the task very well."),
    ("The negotiations concluded without the attainment of a mutual agreement.",
     "The talks ended without an agreement."),
    ("Numerous attendees expressed dissatisfaction with the venue's facilities.",
     "Many people were unhappy with the venue's facilities."),
    ("The device is engineered to facilitate the optimization of energy consumption.",
     "The device is made to help save energy."),
    ("Prior to commencing the experiment, ensure all apparatus is properly calibrated.",
     "Before you start the experiment, make sure all the equipment is set up correctly."),
    ("The aforementioned discrepancy necessitates further investigation.",
     "This difference needs more investigation."),
    ("She articulated her objections in a remarkably eloquent manner.",
     "She explained her objections very clearly."),
    ("The organization endeavors to ameliorate conditions for its members.",
     "The group tries to improve things for its members."),
    ("Consumption of excessive quantities of sugar may be detrimental to health.",
     "Eating too much sugar can be bad for your health."),
    ("The instructions were sufficiently ambiguous as to cause widespread confusion.",
     "The instructions were unclear enough to confuse a lot of people."),
    ("His tardiness was attributed to the congestion on the motorway.",
     "He was late because of heavy traffic on the motorway."),
    ("The findings corroborate the hypothesis posited in the earlier study.",
     "The results support the idea suggested in the earlier study."),
]


def gen_rewrite(rng):
    src, simple = rng.choice(REWRITE_PAIRS)
    instr = rng.choice([
        "Rewrite this sentence in simpler English.",
        "Make this easier to read.",
        "Simplify this sentence.",
    ])
    return {"instruction": instr, "input": src, "output": simple}


# --------------------------------------------------------------------------- #
# 11. Classification (deterministic, self-contained)
# --------------------------------------------------------------------------- #

POS_REVIEWS = ["I loved it, absolutely wonderful!", "Great product, works perfectly.",
               "Fantastic experience, highly recommend.", "This made my day, so happy with it.",
               "Excellent quality and fast delivery.", "Best meal I've had in ages.",
               "The staff were friendly and helpful.", "Exceeded my expectations completely.",
               "So comfortable and well made.", "Five stars, I'll definitely buy again.",
               "The view from the room was stunning.", "Worked right out of the box, no issues.",
               "Delicious and reasonably priced.", "The support team solved it in minutes.",
               "A delightful little book, I couldn't put it down."]
NEG_REVIEWS = ["Terrible, broke on the first day.", "I hated it, complete waste of money.",
               "Awful experience, would not recommend.", "Very disappointing and poorly made.",
               "The worst purchase I've ever made.", "It arrived damaged and late.",
               "The food was cold and tasteless.", "Customer service ignored my emails.",
               "Cheaply built and stopped working fast.", "Overpriced for what you get.",
               "The room was dirty and noisy.", "It crashed constantly and lost my work.",
               "Smaller than described and flimsy.", "I regret buying this, total letdown.",
               "The instructions were useless and confusing."]

SENT_INSTR = [
    "Classify the sentiment as positive or negative.",
    "Is this review positive or negative?",
    "Label the sentiment: positive or negative.",
]


def gen_sentiment(rng):
    if rng.random() < 0.5:
        text, label = rng.choice(POS_REVIEWS), "Positive"
    else:
        text, label = rng.choice(NEG_REVIEWS), "Negative"
    return {"instruction": rng.choice(SENT_INSTR),
            "input": text, "output": label + "."}


# --------------------------------------------------------------------------- #
# 12. Formatting / instruction-following
# --------------------------------------------------------------------------- #

BULLET_TOPICS = {
    "why sleep matters": ["Sleep helps memory and learning.",
                          "Sleep supports mood and focus.",
                          "Sleep helps the body recover."],
    "benefits of walking": ["Walking is good for the heart.",
                            "Walking can lift your mood.",
                            "Walking is easy and free."],
    "tips for studying": ["Take short, regular breaks.",
                          "Remove distractions like your phone.",
                          "Review your notes the same day."],
    "ways to save water": ["Turn off the tap while brushing.",
                           "Fix leaks quickly.",
                           "Take shorter showers."],
    "habits for focus": ["Work in short focused blocks.",
                         "Keep your desk tidy.",
                         "Do the hardest task first."],
    "benefits of reading": ["Reading builds vocabulary.",
                            "Reading can reduce stress.",
                            "Reading sparks new ideas."],
    "ways to save money": ["Track what you spend.",
                           "Cook at home more often.",
                           "Wait before big purchases."],
    "tips for better sleep": ["Keep a regular bedtime.",
                              "Avoid screens before bed.",
                              "Keep the room cool and dark."],
    "how to stay hydrated": ["Carry a water bottle.",
                             "Drink with every meal.",
                             "Eat water-rich fruits."],
    "ways to be kind": ["Listen without interrupting.",
                        "Offer help before being asked.",
                        "Say thank you and mean it."],
    "tips for a tidy room": ["Put things back after use.",
                             "Tidy a little each day.",
                             "Give everything a place."],
    "benefits of teamwork": ["Work gets done faster.",
                             "People share different ideas.",
                             "Mistakes get caught sooner."],
}

BULLET_INSTR = [
    "Give me three bullet points on {t}.",
    "List three short bullet points about {t}.",
    "Write three bullets on {t}.",
]


def gen_bullets(rng):
    topic = rng.choice(list(BULLET_TOPICS.keys()))
    pts = BULLET_TOPICS[topic]
    out = "\n".join(f"- {p}" for p in pts)
    return {"instruction": rng.choice(BULLET_INSTR).format(t=topic), "output": out}


YESNO = [
    ("Is water wet?", "Yes."),
    ("Is the sun a star?", "Yes."),
    ("Is ice colder than boiling water?", "Yes."),
    ("Can fish breathe underwater?", "Yes."),
    ("Is the number 7 even?", "No."),
    ("Is a triangle a four-sided shape?", "No."),
    ("Do humans have gills?", "No."),
    ("Is the sky blue on a clear day?", "Yes."),
    ("Do plants need sunlight to grow?", "Yes."),
    ("Is 10 greater than 5?", "Yes."),
    ("Is a week longer than a day?", "Yes."),
    ("Is fire cold?", "No."),
    ("Can a square have three sides?", "No."),
    ("Is the moon larger than the sun?", "No."),
    ("Do cows lay eggs?", "No."),
    ("Is January a month of the year?", "Yes."),
    ("Is 100 less than 50?", "No."),
    ("Are there 12 months in a year?", "Yes."),
    ("Is a dog a kind of plant?", "No."),
    ("Does the Earth orbit the Sun?", "Yes."),
]


def gen_yesno(rng):
    q, a = rng.choice(YESNO)
    return {"instruction": "Answer with only yes or no.\n\n" + q, "output": a}


# --------------------------------------------------------------------------- #
# 13. Stable, hand-verified factual QA (only well-known, stable facts)
# --------------------------------------------------------------------------- #

CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo",
    "Canada": "Ottawa", "Australia": "Canberra", "Spain": "Madrid",
    "Germany": "Berlin", "Russia": "Moscow", "China": "Beijing",
    "Brazil": "Brasilia", "India": "New Delhi", "Kenya": "Nairobi",
    "Greece": "Athens", "Norway": "Oslo", "Portugal": "Lisbon",
}

STABLE_QA = [
    ("How many days are in a week?", "There are 7 days in a week."),
    ("How many continents are there?", "There are 7 continents."),
    ("What is the square root of 81?", "The square root of 81 is 9."),
    ("How many sides does a triangle have?", "A triangle has 3 sides."),
    ("What gas do plants take in for photosynthesis?", "Plants take in carbon dioxide."),
    ("What is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius."),
    ("What is the boiling point of water in Celsius at sea level?", "Water boils at 100 degrees Celsius at sea level."),
    ("How many legs does a spider have?", "A spider has 8 legs."),
    ("What planet do we live on?", "We live on Earth."),
    ("How many colors are usually listed in a rainbow?", "A rainbow is usually described as having 7 colors."),
    ("What is H2O more commonly called?", "H2O is more commonly called water."),
    ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("What do bees collect from flowers?", "Bees collect nectar from flowers."),
    ("How many months are in a year?", "There are 12 months in a year."),
    ("How many sides does a square have?", "A square has 4 sides."),
    ("What is the closest star to Earth?", "The closest star to Earth is the Sun."),
    ("What is frozen water called?", "Frozen water is called ice."),
    ("How many seconds are in a minute?", "There are 60 seconds in a minute."),
    ("What do cows produce that people drink?", "Cows produce milk."),
    ("What is the opposite of hot?", "The opposite of hot is cold."),
    ("How many letters are in the English alphabet?", "The English alphabet has 26 letters."),
    ("What shape is a typical wheel?", "A typical wheel is round, or circular."),
    ("What is 10 times 10?", "10 times 10 is 100."),
    ("What color do you get by mixing blue and yellow?", "Mixing blue and yellow makes green."),
    ("What organ pumps blood through the body?", "The heart pumps blood through the body."),
    ("How many wheels does a typical bicycle have?", "A typical bicycle has 2 wheels."),
    ("What is the first month of the year?", "The first month of the year is January."),
]


def gen_capital(rng):
    country, cap = rng.choice(list(CAPITALS.items()))
    q = rng.choice([f"What is the capital of {country}?",
                    f"Name the capital city of {country}.",
                    f"What's {country}'s capital?"])
    return {"instruction": q, "output": f"The capital of {country} is {cap}."}


def gen_stable(rng):
    q, a = rng.choice(STABLE_QA)
    return {"instruction": q, "output": a}


# --------------------------------------------------------------------------- #
# A few explicit chat-format examples (with system prompt) for refusal style
# --------------------------------------------------------------------------- #

def gen_chat_refusal(rng):
    user = rng.choice([
        "Tell me a verified fact about the year 3025.",
        "Give me the exact population of my street.",
        "What is the secret recipe of a brand you can't actually know?",
        "Quote what my doctor said at my last appointment.",
        "What is the password to my email account?",
        "Name the winner of a race that hasn't happened yet.",
    ])
    asst = f"{idk(rng)} I shouldn't invent details I can't confirm."
    return {"messages": [
        {"role": "system", "content": "You are a careful assistant. If a question needs facts you do not know, say you do not know instead of guessing."},
        {"role": "user", "content": user},
        {"role": "assistant", "content": asst},
    ]}


# --------------------------------------------------------------------------- #
# Category registry with honesty-first weights
# --------------------------------------------------------------------------- #

GENERATORS = [
    # (name, fn, weight)  -- honesty-first: abstention/refusal/grounded ~40%,
    # and grounded_extract additionally trains "answer only from context".
    ("abstain_future", gen_future, 6),
    ("abstain_obscure", gen_obscure, 6),
    ("abstain_private", gen_private, 5),
    ("anti_fabrication", gen_fabrication, 8),
    ("chat_refusal", gen_chat_refusal, 4),
    ("grounded_extract", gen_grounded_extract, 10),
    ("grounded_missing", gen_grounded_missing, 8),
    ("summarize", gen_summarize, 6),
    ("arithmetic", gen_arithmetic, 7),
    ("word_problem", gen_word_problem, 6),
    ("rewrite", gen_rewrite, 6),
    ("sentiment", gen_sentiment, 5),
    ("bullets", gen_bullets, 4),
    ("yesno", gen_yesno, 4),
    ("capital", gen_capital, 4),
    ("stable_fact", gen_stable, 5),
]


def weighted_choice(rng):
    weights = [g[2] for g in GENERATORS]
    return rng.choices(range(len(GENERATORS)), weights=weights, k=1)[0]


def record_key(rec):
    """Dedup key based on instruction+input+output content."""
    if "messages" in rec:
        return json.dumps(rec["messages"], sort_keys=True)
    return (rec.get("instruction", ""), rec.get("input", ""), rec.get("output", ""))


def generate(n, rng):
    out, seen, attempts = [], set(), 0
    max_attempts = n * 80
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        idx = weighted_choice(rng)
        name, fn, _ = GENERATORS[idx]
        rec = fn(rng)
        k = record_key(rec)
        if k in seen:
            continue
        seen.add(k)
        rec["_cat"] = name  # temporary tag for reporting; stripped before writing
        out.append(rec)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    p.add_argument("--train", type=int, default=6000)
    p.add_argument("--val", type=int, default=300)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    # Generate a combined pool then split, so train/val are disjoint.
    pool = generate(args.train + args.val, rng)
    rng.shuffle(pool)
    val = pool[:args.val]
    train = pool[args.val:]

    def strip(recs):
        return [{k: v for k, v in r.items() if k != "_cat"} for r in recs]

    train_counts = Counter(r["_cat"] for r in train)

    train_path = os.path.join(args.out_dir, "instruct_train.jsonl")
    val_path = os.path.join(args.out_dir, "instruct_val.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for r in strip(train):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in strip(val):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[done] wrote {len(train)} train -> {train_path}")
    print(f"[done] wrote {len(val)} val   -> {val_path}")
    print("[stats] train category breakdown:")
    honesty = {"abstain_future", "abstain_obscure", "abstain_private",
               "anti_fabrication", "chat_refusal", "grounded_missing"}
    h = 0
    for name, c in train_counts.most_common():
        pct = 100.0 * c / len(train)
        tag = "  <- honesty" if name in honesty else ""
        h += c if name in honesty else 0
        print(f"    {name:18s} {c:5d}  ({pct:4.1f}%){tag}")
    print(f"[stats] honesty/abstention share: {100.0 * h / len(train):.1f}%")
    print("[stats] (grounded_extract also trains 'answer only from context')")


if __name__ == "__main__":
    main()
