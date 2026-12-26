"""The example of the paper, worked out by listing every case; and what goes wrong without each
assumption of the theorem. Uses exact fractions and no other file of this repository.

python -m guarantee.assumptions
"""

from fractions import Fraction
from itertools import product

GOOD, BAD, HALF = 10, -6, Fraction(1, 2)


def groups(worlds, key):
    found = {}
    for chance, world in worlds:
        found.setdefault(key(world), []).append((chance, world))
    return list(found.values())


def pays(quality):
    return GOOD if quality else BAD


def best_agent(worlds, steps, uses=1, shows_all=False, told_first=False):
    """Best average return. worlds: list of (chance, quality[step][tool]).

    uses        how many tools may be used in one step
    shows_all   the quality of every tool is shown after each step
    told_first  the quality of every tool is shown before each step
    """
    tools = len(worlds[0][1][0])

    def value(worlds, t):
        if t == steps or not worlds:
            return Fraction(0)
        if told_first:
            total = Fraction(0)
            for group in groups(worlds, lambda w: w[t]):
                options = [sum(p * pays(w[t][k]) for p, w in group) for k in range(tools)]
                total += max(0, *options) + value(group, t + 1)
            return total
        options = []
        for used in product((0, 1), repeat=tools):
            if sum(used) > uses:
                continue
            now = sum(p * sum(pays(w[t][k]) for k in range(tools) if used[k]) for p, w in worlds)

            def shown(w, used=used):
                return w[t] if shows_all else tuple(w[t][k] for k in range(tools) if used[k])

            options.append(now + sum(value(group, t + 1) for group in groups(worlds, shown)))
        return max(options)

    return value(worlds, 0)


def constant_quality(law, steps):
    return [(chance, (quality,) * steps) for quality, chance in law.items() if chance]


def one_tool(worlds, steps, charges):
    """Best use of a single tool that costs an extra charges[t]. worlds: (chance, quality[step])."""

    def value(worlds, t):
        if t == steps or not worlds:
            return Fraction(0)
        bad, good = ([(p, w) for p, w in worlds if w[t] == h] for h in (0, 1))
        use = sum(p * (pays(w[t]) - charges[t]) for p, w in worlds)
        return max(value(worlds, t + 1), use + value(bad, t + 1) + value(good, t + 1))

    return value(worlds, 0)


def ceiling(worlds, steps, tools, highest=16):
    """The ceiling at the best whole-number charges, for tools that are all alike."""
    charges = product(range(highest + 1), repeat=steps)
    return min((sum(c) + tools * one_tool(worlds, steps, c), c) for c in charges)


def main():
    independent = {quality: Fraction(1, 4) for quality in product((0, 1), repeat=2)}
    worlds = constant_quality(independent, 2)
    single = [(HALF, (0, 0)), (HALF, (1, 1))]
    limit, charges = ceiling(single, 2, 2)
    best, seeing = best_agent(worlds, 2), best_agent(worlds, 2, told_first=True)
    plan = 2 * (HALF * GOOD + HALF * BAD)
    assert (seeing, plan, best, limit) == (15, 4, 8, 8)
    print("The example of the paper: two tools, two steps, +10 if good, -6 if bad")
    print(f"  seeing which tool is good earns {seeing}; the best plan {plan}; the best agent {best}")
    print(f"  ceiling {limit} at charges {charges}")

    print("\nWithout an assumption the best agent can pass the ceiling:")
    rows = []
    one_good = constant_quality({(0, 1): HALF, (1, 0): HALF}, 2)
    rows.append(
        ("A1", "exactly one tool is good, so a bad result reveals the other", best_agent(one_good, 2), limit)
    )
    rows.append(("A2", "both tools may be used in one step", best_agent(worlds, 2, uses=2), limit))
    rows.append(
        (
            "A3",
            "the quality of both tools is shown after each step",
            best_agent(worlds, 2, shows_all=True),
            limit,
        )
    )
    flips = [(HALF, ((0,), (1,), (1,))), (HALF, ((1,), (0,), (0,)))]
    any_order = [(Fraction(1, 8), q) for q in product((0, 1), repeat=3)]
    rows.append(
        (
            "A4",
            "one tool that always switches after step 1 and never after step 2; the logs show switches half of the time",
            best_agent(flips, 3),
            ceiling(any_order, 3, 1, 4)[0],
        )
    )
    always_good = constant_quality({(1, 1): Fraction(1)}, 2)
    rows.append(
        (
            "A5",
            "both tools are always good now, but were good half of the time in the logs",
            best_agent(always_good, 2),
            limit,
        )
    )
    rows.append(("A6", "the logs are copies of one episode in which both tools were bad", best, 0))
    rows.append(("A7", "episodes with a good tool are missing from the logs", best, 0))
    pays_more = HALF * (20 - 6) + HALF * 20 + HALF * HALF * (20 - 6)
    rows.append(("A8", "the same reading now pays +20 instead of +10", pays_more, limit))
    for name, case, agent, bound in rows:
        assert agent > bound
        print(f"  {name}: {case}: best agent {agent}, ceiling {bound}")


if __name__ == "__main__":
    main()
