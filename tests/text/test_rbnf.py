"""The CLDR RBNF interpreter (T54, D-039), on small rule sets written in the CLDR syntax."""

import pytest

from indichallu.text.rbnf import Speller, parse_rules

# English-like rules exercising every supported construct
RULES = """
%spellout-numbering:
-x: minus >>;
x.x: << point >>;
Inf: infinity;
0: =%spellout-cardinal=;
%%tens:
1: one;
2: =%spellout-cardinal=;
%spellout-cardinal:
-x: minus >>;
x.x: << point >>;
0: zero;
1: one;
2: two;
3: three;
4: four;
5: five;
6: six;
7: seven;
8: eight;
9: nine;
10: ten;
20: twent[y->%%tens>|ies];
90: ninet[y->%%tens>|ies];
100: << hundred[ >>];
1000: <%%prefix< thousand[ >>];
1000000000000000000: =#,##0=;
%%prefix:
1: a;
2: =%spellout-cardinal=;
"""


@pytest.fixture(scope="module")
def sp():
    return Speller(RULES)


def test_rules_skip_signs_fractions_and_patterns():
    rules = parse_rules(RULES)
    assert [r.base for r in rules["%spellout-cardinal"]][-1] == 1000
    assert [r.base for r in rules["%spellout-numbering"]] == [0]


def test_format_follows_the_rules(sp):
    assert sp.format(0) == "zero"
    assert sp.format(20) == "twenties"  # optional text: the "|" branch when remainder is 0
    assert sp.format(21) == "twenty-one"  # another rule set for the remainder
    assert sp.format(25) == "twenty-five"
    assert sp.format(300) == "three hundred"
    assert sp.format(305) == "three hundred five"
    assert sp.format(1000) == "a thousand"  # quotient in another rule set
    assert sp.format(3005) == "three thousand five"
    assert sp.format(5, "%spellout-numbering") == "five"  # whole value in another rule set


def test_longest_reads_back_what_format_writes(sp):
    for n in [*range(0, 11), *range(20, 30), *range(90, 100), 100, 120, 305, 999, 2025, 999999]:
        for rs in ("%spellout-cardinal", "%spellout-numbering"):
            words = sp.format(n, rs).split(" ")
            assert sp.longest(words, [rs]) == (len(words), n), (rs, n)


def test_longest_takes_the_longest_phrase_and_stops_at_other_words(sp):
    assert sp.longest(["three", "hundred", "five", "people"], ["%spellout-cardinal"]) == (3, 305)
    assert sp.longest(["three", "people"], ["%spellout-cardinal"]) == (1, 3)
    assert sp.longest(["people", "three"], ["%spellout-cardinal"]) is None
    # "three hundred" is a prefix of "three hundreds": a phrase ends at a word boundary
    assert sp.longest(["three", "hundreds"], ["%spellout-cardinal"]) == (1, 3)


def test_a_phrase_is_read_only_if_the_rules_spell_its_value_that_way(sp):
    # "twenty five" is not how these rules spell 25 ("twenty-five"), and "twenty" alone is
    # not a number here (20 is "twenties")
    assert sp.longest(["twenty", "five"], ["%spellout-cardinal"]) is None
    assert sp.longest(["one", "hundred"], ["%spellout-cardinal"]) == (2, 100)


def test_a_key_function_applies_to_rules_and_text_alike():
    sp = Speller(RULES, key=str.lower)
    assert sp.longest(["Three", "HUNDRED"], ["%spellout-cardinal"]) == (2, 300)


def test_rule_sets_that_refer_to_each_other_terminate():
    cyclic = "%a:\n0: =%b=;\n%b:\n0: =%a=;\n"
    sp = Speller(cyclic)
    assert sp.longest(["x"], ["%a"]) is None


def test_values_out_of_range_are_rejected(sp):
    with pytest.raises(ValueError):
        sp.format(-1)
