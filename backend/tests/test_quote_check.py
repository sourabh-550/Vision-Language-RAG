"""Unit tests for backend/app/quote_check.py, plus the allow-list test that keeps
the PDF text layer out of the image pipeline. No API calls, no key.

The PDFs are tiny real files made with PyMuPDF in a temporary folder.

Run from the repo root:
    python -m pytest backend/tests
"""

import ast
import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from backend.app.doc_store import file_sha256
from backend.app.quote_check import (
    QUOTE_RULE,
    check_quote,
    numbers_in,
    page_from_text,
    read_page,
    squash,
)

APP_DIR = Path(__file__).resolve().parent.parent / "app"

# The sample PDF's page 2 text layer, as PyMuPDF gives it (₹ comes out as "I").
SAMPLE_P2 = (
    "2.1 Revenue Trend\nRevenue increased consistently from I1,200 crore in FY 2020 to I2,480 crore in FY 2024. "
    "FY 2024 was\nthe strongest year in the five-year period.\n1200\nFY20\n1450\nFY21\n1800\nFY22\n"
    "Total Revenue (I Crore)\nEBITDA Margin\n18.5%\n21.0%\n+2.5 pp\n"
)


def check(text: str, quote: str, **pictures):
    return check_quote(page_from_text(text, **pictures), quote)


# --------------------------------------------------------------------------
# Normalizing
# --------------------------------------------------------------------------

def test_squash_keeps_letters_digits_and_decimal_points_only():
    assert squash("EBITDA Margin\n18.5%\n21.0%\n+2.5 pp") == "ebitdamargin18.521.02.5pp"
    assert squash("₹1,450 Cr.") == "1450cr"
    assert squash("End of sentence. Next") == "endofsentencenext"


def test_superscripts_and_carets_become_inline_digits_like_the_text_layer():
    assert squash("3.3 × 10¹⁸") == squash("3.3 · 1018") == squash("3.3 x 10^18") == "3.31018"


def test_numbers_in_drops_thousands_commas():
    assert numbers_in("I1,200 crore, 1,00,000 and 18.5\n21.0") == ["1200", "100000", "18.5", "21.0"]


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

@pytest.mark.parametrize("quote", [
    "EBITDA Margin 18.5% 21.0% +2.5 pp",  # a table row joined with spaces
    "1450",  # a chart label
    "■1,200 crore in FY 2020",  # missing glyph where ₹ should be
    "TOTAL REVENUE",  # case
    "18.5 %",  # spacing
])
def test_exact_matches(quote):
    result = check(SAMPLE_P2, quote)
    assert (result.status, result.match) == ("verified", "exact")


def test_fuzzy_match_allows_a_small_difference():
    # "from ₹1,200" vs the text layer's "from I1,200": one extra letter.
    result = check(SAMPLE_P2, "from ₹1,200 crore")
    assert (result.status, result.match) == ("verified", "fuzzy")
    assert result.similarity >= 0.9


def test_short_quotes_must_be_exact():
    # Only one letter off, but too short (< 12 squashed characters) for fuzzy.
    assert check(SAMPLE_P2, "FY 2024 wos").status == "not_found"


def test_paraphrase_is_not_found():
    assert check("Revenue (Mn USD)\n5,082\n5,040", "Infosys reported revenue of USD 5,082 Mn").status == "not_found"


def test_a_changed_number_is_not_found_even_when_the_rest_matches():
    # The real invented answer: the chart says 1800, the model quoted 1600.
    result = check(SAMPLE_P2, "1600")
    assert result.status == "not_found"
    assert result.missing_numbers == ("1600",)
    assert result.invented
    # Fuzzy would accept the long quote by similarity alone; the number rule rejects it.
    long = check(SAMPLE_P2, "Revenue increased consistently from ■1,600 crore in FY 2020")
    assert long.status == "not_found" and long.missing_numbers == ("1600",)


# Change 2: squashing joins neighbouring numbers, so whole numbers are checked in exact mode too.
def test_450_is_not_found_inside_1450():
    result = check("1200\nFY20\n1450\nFY21", "450")
    assert "450" in squash("1200\nFY20\n1450\nFY21")  # the squashed substring is there...
    assert result.status == "not_found" and result.missing_numbers == ("450",)  # ...but not as a number


def test_1600_is_not_found_inside_16000():
    result = check("Total 16000 units", "1600")
    assert result.status == "not_found" and result.missing_numbers == ("1600",)


def test_5_2_is_not_found_inside_neighbouring_cells():
    result = check("EBITDA Margin\n18.5\n21.0", "5.2")
    assert result.status == "not_found" and result.missing_numbers == ("5.2",)


def test_number_written_differently_still_counts_as_the_same_number():
    assert check("Revenue 1,450", "1450").status == "verified"
    assert check("margin 21.0%", "margin 21%").status == "verified"


def test_ellipsis_splits_the_quote_and_every_piece_must_match():
    good = check(SAMPLE_P2, "Revenue increased consistently ... the strongest year")
    assert good.status == "verified"
    bad = check(SAMPLE_P2, "Revenue increased consistently … the weakest year ever seen")
    assert bad.status == "not_found"


def test_page_without_text_layer():
    result = check("  \n \n", "anything")
    assert result.status == "no_text_layer"
    assert not result.invented


def test_empty_quote_is_not_found():
    assert check(SAMPLE_P2, " ... ").status == "not_found"


def test_not_found_on_a_page_with_any_picture_is_unclear_not_invented():
    # Any size counts: the Attention p4 diagram holding "Mask (opt.)" covers 1.7%, like a logo.
    for cover in (0.017, 0.25):
        result = check(SAMPLE_P2, "Mask (opt.)", picture_count=2, picture_cover=cover)
        assert result.status == "unclear" and result.page_has_pictures and not result.invented
        assert result.page_picture_count == 2 and result.page_picture_cover == cover


def test_not_found_on_a_page_without_pictures_is_invented():
    result = check(SAMPLE_P2, "Mask (opt.)")
    assert result.status == "not_found" and not result.page_has_pictures and result.invented


def test_pictures_do_not_change_a_verified_quote():
    assert check(SAMPLE_P2, "1450", picture_count=1, picture_cover=0.01).status == "verified"


# --------------------------------------------------------------------------
# quotes-v2: numbers and code words must match locally, unchanged and unglued
# --------------------------------------------------------------------------

# Infosys Q1FY27 page 2, the rows around the infy-04 quote, as PyMuPDF gives them.
INFOSYS_P2_ROWS = (
    "PBT \n11,028 \n10,797 \n9,740\n2.1%\n13.2%\nImpact of Labour code \n- \n-\nAdjusted PBT  \n11,028 \n"
    "10,797 \n9,740\n2.1%\n13.2%\nTax Expense \n3,253 \n2,288\n2,816\n42.2%\n15.5%\nEffective tax rate % \n"
    "29.5%\n21.2%\n28.9%\n831bps\n59bps\nMI & Associates \n8 \nReported PAT \n7,775 \n8,509 \n6,924\n-8.6%\n"
    "12.3%\nTax benefit on Labour Code \n-3\n- \n-\nAdj PAT \n7,775 \n"
)
INFOSYS_PDF = Path(__file__).resolve().parents[2] / "eval" / "pdfs" / "infosys_q1fy27.pdf"
INFOSYS_SHA256 = "e828e4856fbfc9500970d53cc942e48b4a2de46623dc688310d0244c9f64dff7"


def test_rule_version():
    assert QUOTE_RULE == "quotes-v2"


def test_adjusted_pat_is_not_found_where_the_page_says_adjusted_pbt():
    # 94% similar: only one letter differs, but it is inside the code word PAT.
    result = check(INFOSYS_P2_ROWS, "Adjusted PAT 11,028")
    assert result.status == "not_found" and result.invented
    assert result.changed_tokens == ("PAT",)
    assert result.similarity > 0.9
    # The page does contain "PAT" and "11,028", just not together; the true rows still verify.
    assert check(INFOSYS_P2_ROWS, "Adjusted PBT 11,028").status == "verified"
    assert check(INFOSYS_P2_ROWS, "Adj PAT 7,775").status == "verified"


@pytest.mark.skipif(not INFOSYS_PDF.exists(), reason="eval/pdfs/infosys_q1fy27.pdf is not downloaded (gitignored)")
def test_adjusted_pat_on_the_real_infosys_page_2():
    assert file_sha256(INFOSYS_PDF) == INFOSYS_SHA256
    page = read_page(INFOSYS_PDF, 2)
    assert page.picture_count == 0
    result = check_quote(page, "Adjusted PAT 11,028")
    assert result.status == "not_found" and result.invented and result.changed_tokens == ("PAT",)


def test_fuzzy_still_forgives_differences_outside_numbers_and_code_words():
    result = check(SAMPLE_P2, "from ₹1,200 crore")  # the text layer has "from I1,200": the extra letter sits beside the number
    assert (result.status, result.match) == ("verified", "fuzzy")


def test_a_different_period_is_not_found():
    page = "Revenue rose 3.3% in Q3FY26 on strong deals"
    assert check(page, "Revenue rose 3.3% in Q3FY25 on strong deals").status == "not_found"
    # Even when every number of the quote is somewhere on the page (v1 would have verified it):
    page_with_25 = page + ". Margin 25%."
    result = check(page_with_25, "Revenue rose 3.3% in Q3FY25 on strong deals")
    assert result.status == "not_found" and result.missing_numbers == () and result.changed_tokens == ("Q3FY25",)


@pytest.mark.parametrize("page, quote", [
    ("Margin in Q3FY26 was 18.37%", "Q3FY2"),  # digit edge goes on into more digits
    ("Revenue in FY2020 was 1,200", "FY202"),
    ("the compatible model", "PAT"),  # letter edge goes on into more letters
    ("PATENT office", "PAT"),
])
def test_glued_code_words_are_not_found(page, quote):
    result = check(page, quote)
    assert result.status == "not_found" and quote in result.changed_tokens


@pytest.mark.parametrize("page, quote", [
    ("Q1FY27 revenue at INR48,211 Cr, up", "revenue at INR 48,211 Cr"),  # letter-digit edge is fine
    ("Revenue in FY 2020 was 1,200", "Revenue in FY2020 was 1,200"),  # a code word may span page tokens
    ("margin 21.0%", "margin 21%"),  # the same number written differently
])
def test_unglued_matches_are_verified(page, quote):
    assert check(page, quote).status == "verified"


def test_number_glued_to_a_longer_number_in_fuzzy_mode_is_not_found():
    page = "Total revenue for the quarter was 111,028 crore. Last year: 11,028."
    result = check(page, "Total revenue for the quarter was 11,028 crore")
    assert result.status == "not_found" and result.missing_numbers == ()  # 11,028 is on the page, elsewhere
    assert "11,028" in result.changed_tokens


# --------------------------------------------------------------------------
# Real PDFs
# --------------------------------------------------------------------------

def _png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def pdf(tmp_path):
    """A 4-page A4 PDF: text; blank; text + a logo-sized picture; text + a half-page picture."""
    path = tmp_path / "test.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Total Revenue 1,450 crore")
    doc.new_page(width=595, height=842)
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 200), "Quarterly report")
    page.insert_image(pymupdf.Rect(40, 40, 140, 80), stream=_png(100, 40))  # 100 x 40 pt: 0.8% of the page
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Figure 2")
    page.insert_image(pymupdf.Rect(0, 100, 595, 521), stream=_png(300, 200))  # about half the page
    doc.save(path)
    doc.close()
    return path


def test_read_page_text_and_numbers(pdf):
    page = read_page(pdf, 1)
    assert page.has_text and page.picture_count == 0
    assert check_quote(page, "Total Revenue 1450 Crore").status == "verified"


def test_blank_pdf_page_has_no_text_layer(pdf):
    assert check_quote(read_page(pdf, 2), "Total Revenue").status == "no_text_layer"


def test_logo_sized_picture_makes_a_not_found_quote_unclear(pdf):
    page = read_page(pdf, 3)
    assert page.picture_count == 1 and 0 < page.picture_cover < 0.01  # a 0.8% logo
    result = check_quote(page, "Annual revenue 9,999")
    assert result.status == "unclear" and not result.invented


def test_half_page_picture_counts_as_pictures(pdf):
    page = read_page(pdf, 4)
    assert page.picture_count == 1 and 0.4 < page.picture_cover < 0.6  # aspect ratio kept: ~47%
    result = check_quote(page, "Mask (opt.)")
    assert result.status == "unclear" and not result.invented


def test_read_page_out_of_range(pdf):
    with pytest.raises(ValueError, match="out of range"):
        read_page(pdf, 5)


# --------------------------------------------------------------------------
# Image-only rule: an allow-list for the text layer
# --------------------------------------------------------------------------

TEXT_LAYER_CALLS = {"get_text", "get_textpage", "get_text_words", "get_text_blocks", "search_for", "get_textbox"}
ALLOWED_TEXT_LAYER = {"quote_check.py"}
ALLOWED_QUOTE_CHECK_IMPORTERS = {"eval_answers.py", "eval_text_baseline.py", "locate.py", "verify.py"}


def _modules():
    return sorted(APP_DIR.glob("*.py"))


def test_only_quote_check_reads_the_text_layer():
    offenders = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        if names & TEXT_LAYER_CALLS and path.name not in ALLOWED_TEXT_LAYER:
            offenders.append(f"{path.name}: {sorted(names & TEXT_LAYER_CALLS)}")
    assert not offenders, "Only quote_check.py may read the PDF text layer: " + "; ".join(offenders)


def test_only_the_checking_modules_import_quote_check():
    offenders = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = (node.module or "").split(".")[-1]
                hits = imported == "quote_check" or any(a.name == "quote_check" for a in node.names)
            elif isinstance(node, ast.Import):
                hits = any(a.name.split(".")[-1] == "quote_check" for a in node.names)
            else:
                continue
            if hits and path.name not in ALLOWED_QUOTE_CHECK_IMPORTERS:
                offenders.append(path.name)
    assert not offenders, "These modules may not import quote_check: " + ", ".join(offenders)


def test_search_and_model_input_never_reach_the_text_layer():
    # Follow the imports: nothing that finds pages or builds the model's input may
    # lead to quote_check.py, not even through another module.
    imports = {}
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {(n.module or "").split(".")[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imports[path.stem] = {n for n in names if (APP_DIR / f"{n}.py").is_file()}

    def reachable(module, seen):
        for name in imports.get(module, set()) - seen:
            seen.add(name)
            reachable(name, seen)
        return seen

    for module in ("search", "answer", "doc_store", "embed_v4", "embed_images", "clip_store", "pdf_to_image"):
        assert "quote_check" not in reachable(module, set()), f"{module}.py reaches the text layer"
    assert "quote_check" in reachable("service", set())  # the scan does follow imports


def test_allow_list_scan_sees_the_allowed_module():
    # Guard against a scan that silently finds nothing.
    assert "get_text" in (APP_DIR / "quote_check.py").read_text(encoding="utf-8")
    assert len(_modules()) > 10
