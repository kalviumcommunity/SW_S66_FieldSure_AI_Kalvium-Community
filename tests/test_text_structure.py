"""Tests for PDF text structure restoration (src/text_structure.py)."""

from src.text_structure import (
    assign_pages,
    join_pages,
    looks_like_heading,
    remove_page_furniture,
    restore_structure,
    strip_page_markers,
)


def test_wrapped_lines_are_joined_and_headings_detected() -> None:
    raw = (
        "Dengue Field Guide\n"
        "Dengue is a viral infection spread by the bites of infected\n"
        "Aedes mosquitoes that are active during the day.\n"
        "Preventing bites\n"
        "Wear long sleeves and use repellent.\n"
    )
    rebuilt = restore_structure(raw)
    assert "## Dengue Field Guide" in rebuilt
    assert "## Preventing bites" in rebuilt
    assert "spread by the bites of infected Aedes mosquitoes" in rebuilt


def test_bullet_glyphs_on_their_own_line_become_list_items() -> None:
    # pypdf emits some bullet glyphs (here DEL, \x7f) and numbers on separate lines.
    raw = "Symptoms include:\n\x7f\nSevere headache.\n\x7f\nPain behind the eyes.\n1.\nWet your hands.\n"
    rebuilt = restore_structure(raw)
    assert "- Severe headache." in rebuilt
    assert "- Pain behind the eyes." in rebuilt
    assert "- Wet your hands." in rebuilt


def test_paragraph_after_list_is_not_glued_to_last_item() -> None:
    raw = "Signs:\n- Feeling weak.\nPeople with these signs should seek care.\n"
    rebuilt = restore_structure(raw)
    assert "- Feeling weak.\n" in rebuilt + "\n"
    assert "Feeling weak. People" not in rebuilt


def test_sentence_continuing_on_next_page_is_not_split() -> None:
    text = join_pages([
        "Referral\nThe person should be referred with a completed",
        "referral slip that records the time of referral.\nNext section\nMore text here.",
    ])
    rebuilt = restore_structure(text)
    assert "with a completed referral slip that records" in rebuilt
    assert "[[page:2]]" in rebuilt


def test_heading_heuristic_rejects_sentences_and_continuations() -> None:
    assert looks_like_heading("Warning signs of severe dengue", "Previous sentence.", "The symptoms...")
    assert not looks_like_heading("Seek care immediately.", "Previous sentence.", "Next")
    assert not looks_like_heading("the bites of infected", "Previous sentence.", "Next")
    assert not looks_like_heading("Short line", "a wrapped line without a full stop", "Next")
    assert not looks_like_heading("Dangling heading", "Previous sentence.", "continues in lowercase")


def test_page_furniture_removed_but_bullet_markers_kept() -> None:
    pages = [
        "FieldSure demo header\nBody of page one.\n\x7f\nItem\nPage 1 of 2",
        "FieldSure demo header\nBody of page two.\n\x7f\nItem two\n2",
    ]
    cleaned = remove_page_furniture(pages)
    assert all("FieldSure demo header" not in page for page in cleaned)
    assert "Page 1 of 2" not in cleaned[0]
    assert "\x7f" in cleaned[0] and "\x7f" in cleaned[1]
    assert "Body of page two." in cleaned[1]


def test_assign_pages_tracks_page_ranges_and_strips_markers() -> None:
    chunks = [
        "[[page:1]]\n## Intro\nFirst chunk text.",
        "[Section: Intro]\nStill on page one.\n[[page:2]]\nNow on page two.",
        "[Section: Next]\nEntirely on page two.",
    ]
    paged = assign_pages(chunks)
    assert [(start, end) for _, start, end in paged] == [(1, 1), (1, 2), (2, 2)]
    assert all("[[page:" not in text for text, _, _ in paged)


def test_assign_pages_without_markers_returns_none() -> None:
    assert assign_pages(["plain text chunk"]) == [("plain text chunk", None, None)]
    assert strip_page_markers("a\n[[page:3]]\nb") == "a\n\nb"
