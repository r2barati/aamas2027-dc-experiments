"""The recorded answers of five small language models to multiple-choice exam questions.

answers/<model>.csv, one line per question:
  set           first: 40 questions on each of 57 topics (MMLU); fresh: 50 further questions on the 18 test
                topics; medicine: 50 questions on each of 16 subjects of another exam (MedMCQA)
  question      its number in the source file (medicine: plus 100,000)
  right         position of the right letter, 0 to 3
  answer        the letter that the model finds most likely
  confidence    its share of the chance that the model gives to the four letters
  on_letters    the chance that the model gives to the four letters together

No question texts are stored here.
"""

from pathlib import Path

import numpy as np

from common.tables import read_table

FOLDER = Path(__file__).with_name("answers")
MODELS = ("qwen", "qwenmath", "llama", "smol", "gemma")
LETTERS = 4
BANDS = (0.5, 0.75, 0.95)  # confidence is used in four bands


def split_topics(count):
    """27 topics for the logs, 12 used to develop the method, 18 for the test."""
    order = np.random.default_rng(2027).permutation(count)
    return order[:27], order[27:39], order[39:]


def load_answers():
    """For each part a dictionary with answer and band [question, model], right [question], and topics.
    Questions are ordered by topic; all topics of a part have equally many."""
    tables = [read_table(FOLDER / f"{model}.csv") for model in MODELS]
    lines = []  # for each model: (set, topic, question) -> line of its table
    for table in tables:
        keys = zip(table["set"].tolist(), table["topic"].tolist(), table["question"].tolist())
        lines.append({key: line for line, key in enumerate(keys)})
    answered = set.intersection(*[set(found) for found in lines])
    topics = sorted({topic for part, topic, _ in answered if part == "first"})
    logs, _, test = split_topics(len(topics))

    def part(name, chosen):
        groups = [sorted(key for key in answered if key[0] == name and key[1] == topic) for topic in chosen]
        each = min(map(len, groups))
        keys = [key for group in groups for key in group[:each]]

        def column(field):
            return np.array([[table[field][line[key]] for table, line in zip(tables, lines)] for key in keys])

        return dict(
            answer=column("answer"),
            band=np.searchsorted(BANDS, column("confidence"), side="right"),
            right=column("right")[:, 0],
            topics=list(chosen),
        )

    subjects = sorted({topic for name, topic, _ in answered if name == "medicine"})
    return dict(
        logs=part("first", [topics[i] for i in logs]),
        fresh=part("fresh", [topics[i] for i in test]),
        medicine=part("medicine", subjects),
    )


def as_symbols(answer, band):
    """One number per answer: 0 is kept for "not asked", then 1 + 4 letter + band."""
    return 1 + 4 * answer + band
