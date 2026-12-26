"""Asks the five small language models again, on this computer and for free. Needs llama-cpp-python, the
five model files and the two question files (see README.md in this folder for the links). About 20,000
questions take many hours without a graphics card, so the recorded answers are in answers/.

python -m exams.ask_models <folder> <model> <set>

folder: holds the model files, mmlu_test.parquet and medmcqa_validation.parquet
model:  qwen, qwenmath, llama, smol or gemma
set:    first, fresh or medicine (see answers.py)

One forward pass per question. The answer is the most likely of the letters A to D; the confidence is its
share of the chance of the four letters. Writes <folder>/<model>.csv and goes on where it stopped.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from exams.answers import split_topics

FILES = dict(
    qwen="Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
    qwenmath="Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf",
    llama="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    smol="SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
    gemma="gemma-2-2b-it-Q4_K_M.gguf",
)
# The chat format of llama puts the day's date in the prompt, which changes some answers a little. These are
# the days on which the recorded answers were given; the medical questions passed midnight after 740.
DATES = dict(first="24 Dec 2026", fresh="25 Dec 2026", medicine="24 Dec 2026")
LAST_BEFORE_MIDNIGHT = 740
FIELDS = ("set", "topic", "question", "right", "answer", "confidence", "on_letters")


def read_questions(path, topic):
    import pyarrow.parquet

    groups = {}
    for number, question in enumerate(pyarrow.parquet.read_table(path).to_pylist()):
        groups.setdefault(question[topic], []).append((number, question))
    return groups


def in_turn(groups, count):
    """One question of each topic after another, so that a run that stops early covers all topics."""
    return [
        (topic, *questions[q])
        for q in range(count)
        for topic, questions in groups.items()
        if q < len(questions)
    ]


def exam_questions(folder, count):
    """The first `count` questions of each topic, in a fixed random order."""
    groups, random = read_questions(folder / "mmlu_test.parquet", "subject"), np.random.default_rng(0)
    chosen = {}
    for topic in sorted(groups):
        order = random.permutation(len(groups[topic]))[:count]
        chosen[topic] = [groups[topic][i] for i in order]
    return in_turn(chosen, count)


def fresh_questions(folder):
    """Questions 41 to 90 of the 18 test topics."""
    questions = exam_questions(folder, 90)
    topics = sorted({topic for topic, _, _ in questions})
    test = {topics[i] for i in split_topics(len(topics))[2]}
    before = {(topic, number) for topic, number, _ in exam_questions(folder, 40)}
    return [q for q in questions if q[0] in test and q[:2] not in before]


def medical_questions(folder):
    """50 questions of each subject with at least 50. The options are put in a random order, because the
    right one is listed first too often in the file."""
    groups = read_questions(folder / "medmcqa_validation.parquet", "subject_name")
    random, chosen = np.random.default_rng(1), {}
    for subject in sorted(groups):
        if len(groups[subject]) < 50 or subject == "Unknown":
            continue
        for i in random.permutation(len(groups[subject]))[:50]:
            number, question = groups[subject][i]
            order = random.permutation(4)
            options = [question[name] for name in ("opa", "opb", "opc", "opd")]
            shown = dict(
                question=question["question"],
                choices=[options[k] for k in order],
                answer=int(np.where(order == question["cop"])[0][0]),
            )
            chosen.setdefault(subject, []).append((100_000 + number, shown))
    return in_turn(chosen, 50)


def prompt(topic, question):
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", question["choices"]))
    return (
        f"Question on {topic.replace('_', ' ')}. Reply with the letter of the right answer only.\n\n"
        f"{question['question']}\n{options}\nAnswer:"
    )


class Model:
    def __init__(self, path):
        import llama_cpp
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        self.library = llama_cpp
        self.model = m = llama_cpp.Llama(
            str(path), n_ctx=2048, n_batch=512, n_threads=1, n_threads_batch=1, verbose=False, seed=0
        )
        self.formatter = Jinja2ChatFormatter(
            template=m.metadata["tokenizer.chat_template"],
            eos_token=m._model.token_get_text(m.token_eos()),
            bos_token=m._model.token_get_text(m.token_bos()),
        )
        self.letters = [  # each letter with and without a space before it
            {m.tokenize(text.encode(), add_bos=False, special=False)[-1] for text in (letter, " " + letter)}
            for letter in "ABCD"
        ]

    def answer(self, text, date):
        """Letter, confidence, and chance on the four letters. None if the question is too long."""
        m = self.model
        message = self.formatter(messages=[dict(role="user", content=text)], date_string=date).prompt
        tokens = m.tokenize(message.encode(), add_bos=False, special=True)
        if len(tokens) > 2000:
            return None
        m.reset()
        m.eval(tokens)
        scores = self.library.llama_get_logits_ith(m._ctx.ctx, -1)
        scores = np.array(np.ctypeslib.as_array(scores, shape=(m.n_vocab(),)), float)
        chance = np.exp(scores - scores.max())
        chance /= chance.sum()
        letters = np.array([sum(chance[token] for token in tokens) for tokens in self.letters])
        return (
            int(letters.argmax()),
            round(float(letters.max() / letters.sum()), 4),
            round(float(letters.sum()), 3),
        )


def main():
    if len(sys.argv) != 4 or sys.argv[2] not in FILES or sys.argv[3] not in ("first", "fresh", "medicine"):
        sys.exit(__doc__)
    folder, name, part = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    questions = dict(
        first=lambda: exam_questions(folder, 40),
        fresh=lambda: fresh_questions(folder),
        medicine=lambda: medical_questions(folder),
    )[part]()
    output, done = folder / f"{name}.csv", set()
    if output.exists():
        with open(output, newline="") as file:
            done = {(line["set"], int(line["question"])) for line in csv.DictReader(file)}
    model = Model(folder / FILES[name])
    with open(output, "a", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if not done:
            writer.writerow(FIELDS)
        for place, (topic, number, question) in enumerate(questions):
            if (part, number) in done:
                continue
            next_day = part == "medicine" and place >= LAST_BEFORE_MIDNIGHT
            answer = model.answer(prompt(topic, question), DATES["fresh"] if next_day else DATES[part])
            if answer:
                writer.writerow((part, topic, number, question["answer"], *answer))
                file.flush()


if __name__ == "__main__":
    main()
