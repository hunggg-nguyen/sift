"""Quality gate for crawled pages: keep substantive prose, drop shells.

A crawl of a docs site also hits 404 pages, login walls, cookie interstitials,
tag/index pages that are lists of links, and auto-generated stubs. Indexing them
costs embeddings and pollutes similarity search, so each page is checked before
it's queued. Rules only: cheap, explainable, and each rejection has a reason.
"""

from __future__ import annotations

import re

from sift.pipeline.models import Page

# Shell pages: errors, bot walls, consent screens, login prompts.
_BOILERPLATE = re.compile(
    r"(?i)\b(page not found|404 not found|not found \(404\)|access denied|forbidden|"
    r"enable javascript|verify you are (a )?human|just a moment|attention required|"
    r"sign in to continue|log in to continue|cookie (policy|settings|preferences))\b"
)
# Share of distinct words below which a page is a repeated template/list.
_MIN_UNIQUE_RATIO = 0.2
# Share of letters below which it's a data dump (numbers, symbols), not prose.
# Docs with code samples sit around 0.55-0.75, so 0.4 keeps them.
_MIN_ALPHA_RATIO = 0.4
# A boilerplate phrase only disqualifies a page that's short; a long article
# can mention "cookie policy" in its footer.
_BOILERPLATE_MAX_WORDS = 400
# Words from the top of the page scanned for boilerplate phrases.
_HEAD_WORDS = 200
# Characters sampled for the letter-share check (a prefix is representative).
_ALPHA_SAMPLE = 5000


def quality_ok(page: Page, min_words: int = 150) -> tuple[bool, str]:
    """(True, "ok") or (False, reason). Reasons are short, stable strings used
    as report keys: too short, boilerplate, repetitive, not prose."""
    words = page.text.split()
    if len(words) < min_words:
        return False, "too short"
    head = " ".join(words[:_HEAD_WORDS])
    if len(words) < _BOILERPLATE_MAX_WORDS and (
        _BOILERPLATE.search(page.title or "") or _BOILERPLATE.search(head)
    ):
        return False, "boilerplate"
    if len({w.lower() for w in words}) / len(words) < _MIN_UNIQUE_RATIO:
        return False, "repetitive"
    sample = page.text[:_ALPHA_SAMPLE]
    if sum(ch.isalpha() for ch in sample) / max(1, len(sample)) < _MIN_ALPHA_RATIO:
        return False, "not prose"
    return True, "ok"
