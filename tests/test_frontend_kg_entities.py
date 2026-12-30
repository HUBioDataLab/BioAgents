"""Knowledge-graph entity chips in the run view, run in Node rather than read.

CROssBAR names every node by a CURIE. `render.js` turns those, wherever a
model put them (a final_answer dict, Cypher rows, markdown, a CSV cell),
into linked chips. The IDs and names are model output, so the tests below
are mostly about what must *not* become markup or a link.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
RENDER_JS = ROOT / "frontend/static/js/render.js"
APP_JS = ROOT / "frontend/static/js/app.js"
RUN_VIEW_CSS = ROOT / "frontend/static/css/run-view.css"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def evaluate(expression: str, *args: Any) -> Any:
    """Evaluate *expression* with render.js exports as ``m`` and *args* as ``a``."""
    script = (
        f"const m = require({json.dumps(str(RENDER_JS))});\n"
        "const a = JSON.parse(process.argv[1]);\n"
        f"process.stdout.write(JSON.stringify({expression}));\n"
    )
    done = subprocess.run(
        ["node", "-e", script, json.dumps(list(args))],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def chips(html: str) -> list[str]:
    """The CURIEs that became chips, in order."""
    return re.findall(r'data-curie="([^"]+)"', html)


class TestParseCurie:
    @pytest.mark.parametrize(
        ("curie", "kind", "url"),
        [
            ("uniprot:P00519", "protein", "https://www.uniprot.org/uniprotkb/P00519"),
            ("ncbigene:25", "gene", "https://www.ncbi.nlm.nih.gov/gene/25"),
            ("drugbank:DB00619", "drug", "https://go.drugbank.com/drugs/DB00619"),
            (
                "chembl:CHEMBL941",
                "compound",
                "https://www.ebi.ac.uk/chembl/compound_report_card/CHEMBL941/",
            ),
            ("mondo:0011996", "disease", "https://monarchinitiative.org/MONDO:0011996"),
            ("go:0005515", "go", "https://www.ebi.ac.uk/QuickGO/term/GO:0005515"),
            ("hp:0000001", "phenotype", "https://hpo.jax.org/browse/term/HP:0000001"),
            (
                "reactome:R-HSA-109582",
                "pathway",
                "https://reactome.org/content/detail/R-HSA-109582",
            ),
            ("kegg.pathway:hsa05220", "pathway", "https://www.kegg.jp/entry/hsa05220"),
            ("eccode:2.7.10.2", "enzyme", "https://enzyme.expasy.org/EC/2.7.10.2"),
            ("eccode:1.-.-.-", "enzyme", "https://enzyme.expasy.org/EC/1.-.-.-"),
            (
                "interpro:IPR000719",
                "domain",
                "https://www.ebi.ac.uk/interpro/entry/InterPro/IPR000719/",
            ),
            (
                "ncbitaxon:9606",
                "organism",
                "https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=9606",
            ),
            (
                "meddra:10000005",
                "sideeffect",
                (
                    "https://bioportal.bioontology.org/ontologies/MEDDRA?p=classes&conceptid="
                    "http%3A%2F%2Fpurl.bioontology.org%2Fontology%2FMEDDRA%2F10000005"
                ),
            ),
        ],
    )
    def test_every_crossbar_prefix_links_to_its_source(
        self, curie: str, kind: str, url: str
    ) -> None:
        parsed = evaluate("m.parseCurie(a[0])", curie)

        assert parsed["kind"] == kind
        assert parsed["url"] == url

    def test_prefix_case_and_surrounding_space_do_not_matter(self) -> None:
        parsed = evaluate("m.parseCurie(a[0])", "  UniProt:P00519 ")

        assert parsed["prefix"] == "uniprot"
        assert parsed["local"] == "P00519"
        assert parsed["source"] == "UniProt"

    @pytest.mark.parametrize(
        "value",
        [
            "javascript:alert(1)",
            "uniprot:",
            ":P00519",
            "P00519",
            "uniprot:P0<img>",
            'uniprot:P0"onmouseover=x',
            "uniprot:P0/../x",
            "uniprot:.P0",
            "uniprot:P0.",
            "notadb:123",
        ],
    )
    def test_anything_but_a_known_prefix_and_plain_id_is_not_a_curie(self, value: str) -> None:
        assert evaluate("m.parseCurie(a[0])", value) is None

    def test_non_strings_are_not_curies(self) -> None:
        assert evaluate("[m.parseCurie(5), m.parseCurie(null), m.parseCurie({})]") == [
            None,
            None,
            None,
        ]


class TestEntityChip:
    def test_a_chip_is_a_safe_link_with_source_name_and_id(self) -> None:
        html = evaluate("m.renderEntityChip(a[0], a[1])", "uniprot:P00519", "ABL1")

        assert 'class="kg-chip kg-protein"' in html
        assert 'href="https://www.uniprot.org/uniprotkb/P00519"' in html
        assert 'target="_blank"' in html
        assert 'rel="noopener noreferrer"' in html
        assert '<span\n        class="kg-chip-source">UniProt</span>' in html
        assert 'class="kg-chip-name">ABL1</span>' in html
        assert '<span class="kg-chip-id">P00519</span>' in html
        assert 'title="ABL1 — uniprot:P00519 · open in UniProt"' in html

    def test_a_name_from_the_model_is_escaped_everywhere(self) -> None:
        html = evaluate("m.renderEntityChip(a[0], a[1])", "uniprot:P00519", '<img src=x>"')

        assert "<img" not in html
        assert "&lt;img src=x&gt;&quot;" in html

    def test_without_a_name_the_chip_shows_source_and_id_only(self) -> None:
        html = evaluate("m.renderEntityChip(a[0])", "drugbank:DB00619")

        assert "kg-chip-name" not in html
        assert 'title="drugbank:DB00619 · open in DrugBank"' in html

    def test_a_node_label_overrides_the_prefix_colour_but_not_an_unknown_one(self) -> None:
        drug = evaluate("m.renderEntityChip(a[0], '', 'drug')", "chembl:CHEMBL941")
        bogus = evaluate("m.renderEntityChip(a[0], '', 'x onclick')", "chembl:CHEMBL941")

        assert 'class="kg-chip kg-drug"' in drug
        assert 'class="kg-chip kg-compound"' in bogus

    def test_something_that_is_not_a_curie_is_only_escaped(self) -> None:
        assert evaluate("m.renderEntityChip(a[0])", "<b>x</b>") == "&lt;b&gt;x&lt;/b&gt;"

    def test_every_kind_a_chip_can_take_is_styled(self) -> None:
        kinds = evaluate("[...new Set(Object.values(m.KG_PREFIXES).map(v => v[0]))]")
        css = RUN_VIEW_CSS.read_text(encoding="utf-8")

        assert len(kinds) >= 13
        for kind in kinds:
            assert f".kg-{kind} {{ --kg: var(--kg-{kind}); }}" in css
            assert css.count(f"--kg-{kind}:") == 2, f"{kind} needs a light and a dark colour"


class TestEntitiesInText:
    def test_curies_in_text_become_chips_and_the_rest_is_escaped(self) -> None:
        html = evaluate(
            "m.renderTextWithEntities(a[0])",
            "<i>Imatinib</i> drugbank:DB00619 treats mondo:0011996.",
        )

        assert chips(html) == ["drugbank:DB00619", "mondo:0011996"]
        assert html.startswith("&lt;i&gt;Imatinib&lt;/i&gt; <a ")
        assert html.endswith("</a>.")

    @pytest.mark.parametrize(
        "text",
        [
            "https://example.org/uniprot:P00519",
            "file.uniprot:P00519",
            "xuniprot:P00519",
            "#uniprot:P00519",
            "notadb:123",
        ],
    )
    def test_a_curie_glued_to_a_url_or_word_is_left_alone(self, text: str) -> None:
        html = evaluate("m.renderTextWithEntities(a[0])", text)

        assert chips(html) == []

    def test_plain_text_comes_back_escaped_and_unchanged(self) -> None:
        assert evaluate("m.renderTextWithEntities(a[0])", "a < b") == "a &lt; b"
        assert evaluate("m.renderTextWithEntities(null)") == ""


class TestLinkifyMarkdown:
    def test_text_and_inline_code_curies_become_chips(self) -> None:
        html = evaluate(
            "m.linkifyEntities(a[0])",
            "<p>Imatinib, <code>drugbank:DB00619</code> treats mondo:0011996.</p>",
        )

        assert chips(html) == ["drugbank:DB00619", "mondo:0011996"]
        assert "<code>" not in html
        assert html.startswith("<p>Imatinib, <a class=")
        assert html.endswith("</a>.</p>")

    def test_links_and_code_blocks_are_left_as_written(self) -> None:
        source = (
            '<p><a href="https://x">uniprot:P00519</a> '
            "<pre><code>go:0005515</code></pre> "
            "<code>not a curie</code> hp:0000001</p>"
        )

        html = evaluate("m.linkifyEntities(a[0])", source)

        assert chips(html) == ["hp:0000001"]
        assert '<a href="https://x">uniprot:P00519</a>' in html
        assert "<pre><code>go:0005515</code></pre>" in html
        assert "<code>not a curie</code>" in html

    def test_a_stray_closing_tag_does_not_disable_linking_afterwards(self) -> None:
        html = evaluate("m.linkifyEntities(a[0])", "</a></pre> uniprot:P00519")

        assert chips(html) == ["uniprot:P00519"]

    def test_inline_code_inside_a_link_stays_code(self) -> None:
        html = evaluate(
            "m.linkifyEntities(a[0])", '<a href="https://x"><code>uniprot:P00519</code></a>'
        )

        assert chips(html) == []

    def test_empty_input_is_empty_output(self) -> None:
        assert evaluate("m.linkifyEntities(undefined)") == ""


class TestResultValues:
    def test_a_curie_string_value_is_a_chip(self) -> None:
        html = evaluate("m.renderResultValue('target', a[0])", "uniprot:P00519")

        assert chips(html) == ["uniprot:P00519"]

    def test_a_get_node_result_uses_its_label_and_property_name(self) -> None:
        node = {
            "id": "chembl:CHEMBL941",
            "labels": ["Drug", "SmallMolecule"],
            "properties": {"name": "Imatinib"},
        }

        html = evaluate("m.renderResultValue('node', a[0])", node)

        assert 'class="kg-chip kg-drug"' in html
        assert 'class="kg-chip-name">Imatinib</span>' in html

    @pytest.mark.parametrize(
        ("entity", "name"),
        [
            ({"id": "uniprot:P00519", "primary_protein_name": "ABL1"}, "ABL1"),
            ({"id": "ncbigene:25", "gene_symbol": "ABL1", "name": " "}, "ABL1"),
            ({"id": "ncbitaxon:9606", "organism_name": "Homo sapiens"}, "Homo sapiens"),
            ({"properties": {"id": "go:0005515", "name": "protein binding"}}, "protein binding"),
        ],
    )
    def test_names_are_found_wherever_crossbar_puts_them(
        self, entity: dict[str, Any], name: str
    ) -> None:
        html = evaluate("m.renderResultValue('x', a[0])", entity)

        assert f'class="kg-chip-name">{name}</span>' in html

    def test_a_search_hit_label_sets_the_colour(self) -> None:
        hit = {"id": "chembl:CHEMBL941", "label": "Protein", "name": "x"}

        assert 'kg-chip kg-protein"' in evaluate("m.renderResultValue('x', a[0])", hit)

    def test_a_list_of_entities_is_a_row_of_chips_capped_at_forty(self) -> None:
        ids = [f"uniprot:P{i:05d}" for i in range(45)]

        html = evaluate("m.renderResultValue('targets', a[0])", ids)

        assert html.startswith('<span class="kg-chips">')
        assert len(chips(html)) == 40
        assert '<span class="kg-more">+5 more</span>' in html

    def test_exactly_forty_entities_need_no_more_marker(self) -> None:
        ids = [f"uniprot:P{i:05d}" for i in range(40)]

        html = evaluate("m.renderResultValue('targets', a[0])", ids)

        assert len(chips(html)) == 40
        assert "kg-more" not in html

    def test_a_list_with_one_non_entity_stays_plain_data(self) -> None:
        html = evaluate("m.renderResultValue('mixed', a[0])", ["uniprot:P00519", "ABL1"])

        assert chips(html) == []
        assert html.lstrip().startswith("<pre")

    def test_an_empty_list_or_unknown_object_stays_plain_data(self) -> None:
        assert evaluate("m.renderResultValue('x', [])").lstrip().startswith("<pre")
        assert chips(evaluate("m.renderResultValue('x', a[0])", {"id": "P00519"})) == []

    def test_a_plain_string_with_curies_gets_chips_inline(self) -> None:
        html = evaluate("m.renderResultValue('note', a[0])", "ABL1 is uniprot:P00519 <b>")

        assert html.startswith('<span class="break-words">ABL1 is <a ')
        assert html.endswith("&lt;b&gt;</span>")


class TestRowTables:
    def test_cypher_rows_pair_id_and_name_columns_into_chips(self) -> None:
        rows = [
            {"drug_id": "drugbank:DB00619", "drug_name": "Imatinib", "n": 3},
            {"drug_id": "drugbank:DB01254", "drug_name": "Dasatinib", "n": None},
        ]

        html = evaluate("m.renderResultValue('rows', a[0])", rows)

        assert html.startswith('<div class="kg-rows"><table><thead><tr>')
        assert "<th>drug_id</th><th>n</th></tr>" in html
        assert "<th>drug_name</th>" not in html
        assert 'class="kg-chip-name">Imatinib</span>' in html
        assert 'class="kg-chip-name">Dasatinib</span>' in html
        assert "<td>3</td>" in html
        assert "<td></td>" in html

    @pytest.mark.parametrize(
        ("id_column", "name_column"),
        [
            ("drugId", "drugName"),
            ("geneID", "geneLabel"),
            ("gene_id", "gene_symbol"),
            ("target_id", "target_label"),
            ("id", "_name"),
        ],
    )
    def test_naming_conventions_for_paired_columns(self, id_column: str, name_column: str) -> None:
        rows = [{id_column: "ncbigene:25", name_column: "ABL1"}]

        html = evaluate("m.renderRowsTable(a[0])", rows)

        assert f"<th>{name_column}</th>" not in html
        assert 'class="kg-chip-name">ABL1</span>' in html

    def test_a_name_column_without_an_id_partner_is_kept(self) -> None:
        html = evaluate("m.renderRowsTable(a[0])", [{"drug": "drugbank:DB00619", "name": "x"}])

        assert "<th>drug</th><th>name</th>" in html

    def test_a_non_string_partner_name_is_ignored(self) -> None:
        html = evaluate(
            "m.renderRowsTable(a[0])", [{"drug_id": "drugbank:DB00619", "drug_name": 7}]
        )

        assert "kg-chip-name" not in html

    def test_cells_are_escaped_and_nested_values_shown_as_json(self) -> None:
        rows = [{"note": "<script>x</script>", "props": {"a": "<b>"}}]

        html = evaluate("m.renderRowsTable(a[0])", rows)

        assert "<script>" not in html
        assert "<td>&lt;script&gt;x&lt;/script&gt;</td>" in html
        assert "<td>{&quot;a&quot;:&quot;&lt;b&gt;&quot;}</td>" in html

    def test_columns_are_the_union_across_rows(self) -> None:
        html = evaluate("m.renderRowsTable(a[0])", [{"a": 1}, {"b": 2}])

        assert "<th>a</th><th>b</th>" in html
        assert "<tr><td>1</td><td></td></tr><tr><td></td><td>2</td></tr>" in html

    def test_long_results_show_twenty_five_rows_and_a_count(self) -> None:
        rows = [{"id": f"uniprot:P{i:05d}"} for i in range(30)]

        html = evaluate("m.renderRowsTable(a[0])", rows)

        assert html.count("<tr><td>") == 25
        assert '<p class="kg-more">… 5 more rows</p>' in html

    def test_twenty_five_rows_need_no_count(self) -> None:
        rows = [{"id": f"uniprot:P{i:05d}"} for i in range(25)]

        assert "kg-more" not in evaluate("m.renderRowsTable(a[0])", rows)


def test_the_run_view_routes_answers_previews_and_csv_cells_through_chips() -> None:
    source = APP_JS.read_text(encoding="utf-8")

    assert "contentHtml = linkifyEntities(marked.parse(message.content));" in source
    assert "contentHtml = renderTextWithEntities(message.content);" in source
    assert "${linkifyEntities(marked.parse(preview))}" in source
    assert "${renderTextWithEntities(c)}</td>" in source


ABL1_CARD = {
    "id": "uniprot:P00519",
    "name": "ABL1",
    "labels": ["Protein"],
    "synonyms": [f"syn{i}" for i in range(10)],
    "description": "Non-receptor tyrosine-protein kinase.",
    "description_source": "UniProt",
    "facts": [["gene_names", "ABL1, JTK7"], ["length", "1130"], ["broken"]],
}


class TestEntityCard:
    def test_the_card_shows_name_labels_description_facts_and_a_link_out(self) -> None:
        html = evaluate("m.renderEntityCard(a[0])", ABL1_CARD)

        assert '<div class="kg-card-body kg-protein">' in html
        assert '<h3 class="kg-card-title">ABL1</h3>' in html
        assert '<span class="kg-chip-id">uniprot:P00519</span>' in html
        assert '<span class="kg-chip-source">UniProt</span>' in html
        assert '<p class="kg-card-labels">Protein</p>' in html
        assert "Non-receptor tyrosine-protein kinase." in html
        assert '<span class="kg-card-cite">— UniProt</span>' in html
        assert "<dt>gene names</dt>" in html
        assert "<dd>ABL1, JTK7</dd>" in html
        assert "<dt>length</dt>" in html
        assert "broken" not in html
        assert 'href="https://www.uniprot.org/uniprotkb/P00519"' in html
        assert "Open in UniProt</a>" in html

    def test_synonyms_stop_at_eight(self) -> None:
        html = evaluate("m.renderEntityCard(a[0])", ABL1_CARD)

        assert "<span>Also known as</span> syn0, syn1" in html
        assert "syn7" in html
        assert "syn8" not in html

    def test_labels_join_with_a_dot_and_the_label_sets_the_tint(self) -> None:
        card = {"id": "chembl:CHEMBL941", "labels": ["Drug", "SmallMolecule"]}

        html = evaluate("m.renderEntityCard(a[0])", card)

        assert '<p class="kg-card-labels">Drug · SmallMolecule</p>' in html
        assert '<div class="kg-card-body kg-drug">' in html

    def test_a_bare_card_has_no_empty_sections(self) -> None:
        html = evaluate("m.renderEntityCard(a[0])", {"id": "go:0006915"})

        assert '<h3 class="kg-card-title">go:0006915</h3>' in html
        for section in ("kg-card-labels", "kg-card-syn", "kg-card-desc", "kg-card-facts"):
            assert section not in html
        assert "kg-card-link" in html

    def test_a_description_without_a_source_has_no_cite(self) -> None:
        card = {"id": "go:0006915", "description": "Cell death."}

        html = evaluate("m.renderEntityCard(a[0])", card)

        assert '<p class="kg-card-desc">Cell death.</p>' in html

    @pytest.mark.parametrize("card", [None, "x", {}, {"id": "nope"}])
    def test_an_unusable_payload_says_so_without_a_link(self, card: Any) -> None:
        html = evaluate("m.renderEntityCard(a[0])", card)

        assert html == '<p class="kg-card-note">No details for this entity.</p>'

    def test_every_field_is_escaped(self) -> None:
        evil = "<img src=x onerror=alert(1)>"
        card = {
            "id": "uniprot:P00519",
            "name": evil,
            "labels": [evil],
            "synonyms": [evil],
            "description": evil,
            "description_source": evil,
            "facts": [[evil, evil]],
        }

        html = evaluate("m.renderEntityCard(a[0])", card)

        assert "<img" not in html
        assert html.count("&lt;img src=x onerror=alert(1)&gt;") == 7

    def test_a_message_card_keeps_the_header_and_the_link(self) -> None:
        html = evaluate("m.renderEntityCardMessage(a[0], a[1])", "ncbigene:25", "Loading <now>")

        assert '<div class="kg-card-body kg-gene">' in html
        assert '<h3 class="kg-card-title">ncbigene:25</h3>' in html
        assert '<p class="kg-card-note">Loading &lt;now&gt;</p>' in html
        assert 'href="https://www.ncbi.nlm.nih.gov/gene/25"' in html

    def test_a_message_for_an_unknown_id_is_only_the_note(self) -> None:
        html = evaluate("m.renderEntityCardMessage(a[0], a[1])", "foo:bar", "Nope")

        assert html == '<p class="kg-card-note">Nope</p>'


def test_the_run_view_opens_cards_from_chips_and_escape_closes_them() -> None:
    source = APP_JS.read_text(encoding="utf-8")

    assert "/api/kg/entity?id=${encodeURIComponent(curie)}" in source
    assert (
        "if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;" in source
    )
    assert "card.innerHTML = renderEntityCard(data);" in source
    assert "document.querySelectorAll('.modal-overlay, .kg-card," in source
    # A run scrolls the chat as messages stream; the card follows its chip
    # rather than closing on every scroll.
    assert "if (visible) placeEntityCard(card, kgCardChip);" in source
    assert "kgCardChip.contains(atCentre)" in source
    assert "description.classList.toggle('kg-card-desc-open');" in source


def test_the_card_styles_exist() -> None:
    css = RUN_VIEW_CSS.read_text(encoding="utf-8")

    for selector in ("kg-card", "kg-card-body", "kg-card-title", "kg-card-facts", "kg-card-link"):
        assert f".{selector} {{" in css
    # A long description is clamped so the facts and the link stay in view.
    assert ".kg-card-desc:not(.kg-card-desc-open) {" in css
    assert "-webkit-line-clamp: 6;" in css


class TestResultLayout:
    def test_a_rows_value_sits_under_its_key_at_full_width(self) -> None:
        result = {"file": "a.csv", "rows": [{"drug_id": "drugbank:DB00619"}]}

        html = evaluate("m.renderResultTable(a[0])", result)
        file_entry, rows_entry = html.split('<div class="flex ')[1:3]

        assert file_entry.startswith("gap-3 py-1.5")
        assert '<div class="w-28 flex-shrink-0' in file_entry
        assert rows_entry.startswith("flex-col gap-1 py-1.5")
        assert '<div class="flex-shrink-0 break-words' in rows_entry
        assert "w-28" not in rows_entry
        assert '<div class="kg-rows">' in rows_entry

    def test_numbers_use_the_theme_aware_colour(self) -> None:
        html = evaluate("m.renderResultValue('drugs', 43)")

        assert html == '<span class="font-mono result-number">43</span>'


def test_chips_keep_their_colour_inside_messages_and_tables_drop_the_source() -> None:
    css = RUN_VIEW_CSS.read_text(encoding="utf-8")

    assert ".message-content a.kg-chip { color: var(--kg); text-decoration: none; }" in css
    assert ".kg-rows .kg-chip-source { display: none; }" in css
    assert ".kg-rows .kg-chip-name { max-width: 14rem; }" in css
    assert ".result-number { color: var(--result-number); }" in css
    assert css.count("--result-number:") == 2, "needs a light and a dark colour"
