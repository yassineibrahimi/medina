"""Stopword lists.

* English: Lucene's default English stop set (33 words), the list most BM25
  baselines (Lucene, Elasticsearch, Anserini) use.
* French: the Snowball French stop list.
* Arabic: common particles, prepositions and pronouns.

Arabic stopwords apply in every language, because Arabic-script tokens cannot
collide with Latin-script ones and Arabic text shows up in many corpora.
All lists go through the same normalization as indexed text, so accented and
unaccented forms match.
"""

from __future__ import annotations

ENGLISH = frozenset(
    """
    a an and are as at be but by for if in into is it no not of on or such that the
    their then there these they this to was will with
    """.split()
)

FRENCH = frozenset(
    """
    au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma
    mais me même mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses
    son sur ta te tes toi ton tu un une vos votre vous c d j l à m n s t y été étée
    étées étés étant étante étants étantes suis es est sommes êtes sont serai seras sera
    serons serez seront serais serait serions seriez seraient étais était étions étiez
    étaient fus fut fûmes fûtes furent sois soit soyons soyez soient fusse fusses fût
    fussions fussiez fussent ayant ayante ayantes ayants eu eue eues eus ai as avons
    avez ont aurai auras aura aurons aurez auront aurais aurait aurions auriez
    auraient avais avait avions aviez avaient eut eûmes eûtes eurent aie aies ait
    ayons ayez aient eusse eusses eût eussions eussiez eussent
    """.split()
)

ARABIC = frozenset(
    """
    في من على إلى عن مع هذا هذه ذلك تلك هؤلاء التي الذي الذين و أو ثم لا لم لن ما ماذا
    هل هو هي هم هن أنا نحن أنت أنتم كان كانت يكون تكون قد كل بعد قبل بين عند حتى إن أن
    لكن أي إذا إذ كما أيضا عليه عليها فيه فيها منه منها به بها له لها هناك هنا غير بل
    وقد ولا وفي ومن
    """.split()
)

_BY_LANGUAGE: dict[str, frozenset[str]] = {
    "en": ENGLISH,
    "fr": FRENCH,
    "ar": ARABIC | ENGLISH,
}


def stopwords_for(language: str) -> frozenset[str]:
    """Raw (unnormalized) stopwords for ``language``, plus the Arabic list."""
    return _BY_LANGUAGE.get(language, frozenset()) | ARABIC
