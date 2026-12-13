"""Fresh development prompts, fixed focal site 7 and nearby convolution controls."""

import random

from localize import run


def new_rows():
    templates = [
        "What is the sum of {a} and {b}? Give the number only.",
        "Compute {a} + {b}. Respond with digits only.",
        "Answer with one number and nothing else. How much is {a} plus {b}?",
        "Only print the answer to this addition problem: {a} + {b}.",
    ]
    rng = random.Random(1313)
    pairs = rng.sample([(a, b) for a in range(10, 40) for b in range(31, 50)], 16)
    rows = [
        (str(i), t.format(a=a, b=b), str(a + b))
        for i, t in enumerate(templates)
        for a, b in pairs
    ]
    rows.extend(
        ("copy", f"Repeat only this ID: P{a}t{b}", f"P{a}t{b}") for a, b in pairs
    )
    return rows


if __name__ == "__main__":
    run(new_rows(), "replicate", {6, 7, 9})
