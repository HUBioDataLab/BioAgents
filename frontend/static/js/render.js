/*
 * Rendering helpers for the run view: Python highlighting, result tables,
 * knowledge-graph entity chips, durations.
 *
 * These live apart from app.js because they are pure functions of their
 * input — no DOM, no state, no fetch — which is what makes them testable
 * from the Python suite by parsing this file, and what keeps the escaping
 * rule in one place instead of scattered through a 2,800-line file.
 *
 * Every function here returns HTML, so every one of them escapes first and
 * marks up second. Nothing takes a trusted string: the code it highlights
 * and the results it lays out were both written by a model.
 */

/** HTML-escape. The only way text becomes markup in this file. */
function escapeForHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

/* --------------------------------------------------------------------- */
/* Python highlighting                                                     */
/* --------------------------------------------------------------------- */

const PY_KEYWORDS = new Set([
    'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break',
    'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally',
    'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal',
    'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
]);

const PY_BUILTINS = new Set([
    'abs', 'all', 'any', 'bool', 'bytes', 'dict', 'dir', 'enumerate', 'eval',
    'filter', 'float', 'format', 'frozenset', 'getattr', 'hasattr', 'hash',
    'int', 'isinstance', 'iter', 'len', 'list', 'map', 'max', 'min', 'next',
    'object', 'open', 'ord', 'pow', 'print', 'range', 'repr', 'reversed',
    'round', 'set', 'setattr', 'sorted', 'str', 'sum', 'super', 'tuple',
    'type', 'vars', 'zip', 'self', 'final_answer',
]);

/*
 * One pass, longest-match-first. Triple-quoted strings precede single ones
 * or a docstring would close on its first quote; comments precede strings
 * so a # inside code is not read as one, and strings precede comments in
 * the alternation order below for the opposite case — a # inside a string.
 */
const PY_TOKEN = new RegExp([
    '("""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\')',          // 1 triple strings
    '([rbfu]{0,2}"(?:\\\\.|[^"\\\\\\n])*"|[rbfu]{0,2}\'(?:\\\\.|[^\'\\\\\\n])*\')', // 2 strings
    '(#[^\\n]*)',                                          // 3 comment
    '(@[A-Za-z_][\\w.]*)',                                 // 4 decorator
    '(\\b\\d[\\d_]*\\.?[\\d_]*(?:[eE][-+]?\\d+)?\\b)',     // 5 number
    '([A-Za-z_][A-Za-z0-9_]*)',                            // 6 word
].join('|'), 'g');

/**
 * Syntax-highlight Python as HTML.
 *
 * The code panel used to render every cell in one flat amber, which for a
 * 90-line cell of pandas is a wall rather than something anyone reads.
 */
function highlightPython(code) {
    const source = String(code ?? '');
    let out = '';
    let last = 0;
    let match;

    PY_TOKEN.lastIndex = 0;
    while ((match = PY_TOKEN.exec(source)) !== null) {
        out += escapeForHtml(source.slice(last, match.index));
        last = match.index + match[0].length;
        const text = escapeForHtml(match[0]);

        if (match[1] || match[2]) {
            out += `<span class="tok-str">${text}</span>`;
        } else if (match[3]) {
            out += `<span class="tok-com">${text}</span>`;
        } else if (match[4]) {
            out += `<span class="tok-dec">${text}</span>`;
        } else if (match[5]) {
            out += `<span class="tok-num">${text}</span>`;
        } else if (PY_KEYWORDS.has(match[6])) {
            out += `<span class="tok-kw">${text}</span>`;
        } else if (PY_BUILTINS.has(match[6])) {
            out += `<span class="tok-bi">${text}</span>`;
        } else if (source[last] === '(') {
            out += `<span class="tok-fn">${text}</span>`;
        } else {
            out += text;
        }
    }
    return out + escapeForHtml(source.slice(last));
}

/* --------------------------------------------------------------------- */
/* Results                                                                 */
/* --------------------------------------------------------------------- */

/** Seconds as something a person reads at a glance. */
function formatDuration(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    if (total < 60) return `${total}s`;
    const minutes = Math.floor(total / 60);
    if (minutes < 60) return `${minutes}m ${String(total % 60).padStart(2, '0')}s`;
    return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m`;
}

/** Bytes as KB/MB, because 254339 is not a size anyone pictures. */
function formatBytes(value) {
    const bytes = Number(value);
    if (!Number.isFinite(bytes)) return escapeForHtml(value);
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/* --------------------------------------------------------------------- */
/* Knowledge-graph entities                                                */
/* --------------------------------------------------------------------- */

/*
 * CROssBAR names every node by a Bioregistry CURIE (`uniprot:P00519`,
 * `drugbank:DB00619`, `mondo:0011996`). Wherever one turns up in a result,
 * an answer or a table, it becomes a chip: what kind of thing it is, its
 * name when the data carries one, and a link to the source database.
 *
 * Only prefixes listed here are linked, and only local IDs made of
 * letters, digits, `.`, `_` and `-` are accepted, so a chip can never carry
 * markup or a URL the model chose.
 */

const KG_LOCAL_ID = /^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9-])?$/;

/** prefix -> [kind, source name, URL builder for the local ID]. */
const KG_PREFIXES = {
    'uniprot': ['protein', 'UniProt', id => `https://www.uniprot.org/uniprotkb/${id}`],
    'ncbigene': ['gene', 'NCBI Gene', id => `https://www.ncbi.nlm.nih.gov/gene/${id}`],
    'hgnc': ['gene', 'HGNC', id => `https://www.genenames.org/data/gene-symbol-report/#!/hgnc_id/HGNC:${id}`],
    'ensembl': ['gene', 'Ensembl', id => `https://www.ensembl.org/id/${id}`],
    'drugbank': ['drug', 'DrugBank', id => `https://go.drugbank.com/drugs/${id}`],
    'chembl': ['compound', 'ChEMBL', id => `https://www.ebi.ac.uk/chembl/compound_report_card/${id}/`],
    'chebi': ['compound', 'ChEBI', id => `https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:${id}`],
    'pubchem.compound': ['compound', 'PubChem', id => `https://pubchem.ncbi.nlm.nih.gov/compound/${id}`],
    'mondo': ['disease', 'MONDO', id => `https://monarchinitiative.org/MONDO:${id}`],
    'doid': ['disease', 'DOID', id => `https://disease-ontology.org/?id=DOID:${id}`],
    'efo': ['disease', 'EFO', id => `https://www.ebi.ac.uk/ols4/ontologies/efo/classes?short_form=EFO_${id}`],
    'mesh': ['disease', 'MeSH', id => `https://meshb.nlm.nih.gov/record/ui?ui=${id}`],
    'omim': ['disease', 'OMIM', id => `https://www.omim.org/entry/${id}`],
    'orphanet': ['disease', 'Orphanet', id => `https://www.orpha.net/en/disease/detail/${id}`],
    'hp': ['phenotype', 'HPO', id => `https://hpo.jax.org/browse/term/HP:${id}`],
    'meddra': ['sideeffect', 'MedDRA', id => `https://bioportal.bioontology.org/ontologies/MEDDRA?p=classes&conceptid=${encodeURIComponent(`http://purl.bioontology.org/ontology/MEDDRA/${id}`)}`],
    'reactome': ['pathway', 'Reactome', id => `https://reactome.org/content/detail/${id}`],
    'kegg.pathway': ['pathway', 'KEGG', id => `https://www.kegg.jp/entry/${id}`],
    'wikipathways': ['pathway', 'WikiPathways', id => `https://www.wikipathways.org/pathways/${id}`],
    'go': ['go', 'GO', id => `https://www.ebi.ac.uk/QuickGO/term/GO:${id}`],
    'interpro': ['domain', 'InterPro', id => `https://www.ebi.ac.uk/interpro/entry/InterPro/${id}/`],
    'pfam': ['domain', 'Pfam', id => `https://www.ebi.ac.uk/interpro/entry/pfam/${id}/`],
    'eccode': ['enzyme', 'EC', id => `https://enzyme.expasy.org/EC/${id}`],
    'rhea': ['enzyme', 'Rhea', id => `https://www.rhea-db.org/rhea/${id}`],
    'ncbitaxon': ['organism', 'Taxonomy', id => `https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=${id}`],
    'pdb': ['structure', 'PDB', id => `https://www.rcsb.org/structure/${id}`],
    'pubmed': ['reference', 'PubMed', id => `https://pubmed.ncbi.nlm.nih.gov/${id}/`],
};

/** CROssBAR node labels that say more about an entity than its prefix does. */
const KG_LABEL_KINDS = {
    Protein: 'protein', Gene: 'gene', Drug: 'drug', Compound: 'compound',
    SmallMolecule: 'compound', Disease: 'disease', Phenotype: 'phenotype',
    SideEffect: 'sideeffect', Pathway: 'pathway', GOTerm: 'go',
    BiologicalProcess: 'go', MolecularFunction: 'go', CellularComponent: 'go',
    ProteinDomain: 'domain', EcNumber: 'enzyme', Reaction: 'enzyme',
    OrganismTaxon: 'organism',
};

/** Properties that name a node, most specific first. */
const KG_NAME_KEYS = [
    'name', 'primary_protein_name', 'gene_symbol', 'organism_name', 'symbol', 'label_name',
];

const KG_MAX_CHIPS = 40;
const KG_MAX_ROWS = 25;

const KG_PREFIX_PATTERN = Object.keys(KG_PREFIXES)
    .sort((a, b) => b.length - a.length)
    .map(prefix => prefix.replace('.', '\\.'))
    .join('|');

/** A known CURIE anywhere in text, not glued to a word, path or URL. */
const KG_CURIE_IN_TEXT = new RegExp(
    `(?<![\\w.:/#-])(${KG_PREFIX_PATTERN}):([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9-])?)`,
    'gi',
);

/** `{prefix, local, kind, source, url}` for a known CURIE, else null. */
function parseCurie(value) {
    if (typeof value !== 'string') return null;
    const text = value.trim();
    const colon = text.indexOf(':');
    if (colon <= 0) return null;
    const prefix = text.slice(0, colon).toLowerCase();
    const local = text.slice(colon + 1);
    const known = KG_PREFIXES[prefix];
    if (!known || !KG_LOCAL_ID.test(local)) return null;
    const [kind, source, url] = known;
    return { prefix, local, kind, source, url: url(local) };
}

/** The display name of a node-like object, wherever CROssBAR put it. */
function entityName(entity) {
    const sources = [entity, entity.properties || {}];
    for (const source of sources) {
        for (const key of KG_NAME_KEYS) {
            const value = source[key];
            if (typeof value === 'string' && value.trim()) return value.trim();
        }
    }
    return '';
}

/** The kind a node's own labels give it, which beats a guess from the prefix. */
function entityKind(entity) {
    const labels = [entity.label, ...(Array.isArray(entity.labels) ? entity.labels : [])];
    for (const label of labels) {
        if (KG_LABEL_KINDS[label]) return KG_LABEL_KINDS[label];
    }
    return null;
}

/** A node from search_entities, get_node or a Cypher row, as `{curie, name, kind}`. */
function asEntity(value) {
    if (typeof value === 'string') {
        return parseCurie(value) ? { curie: value.trim(), name: '', kind: null } : null;
    }
    if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
    const id = value.id ?? (value.properties || {}).id;
    if (!parseCurie(id)) return null;
    return { curie: id.trim(), name: entityName(value), kind: entityKind(value) };
}

/** One entity as a linked chip: kind colour, source, name, local ID. */
function renderEntityChip(curie, name = '', kind = null) {
    const parsed = parseCurie(curie);
    if (!parsed) return escapeForHtml(curie);
    const tone = KG_KIND_TONES.has(kind) ? kind : parsed.kind;
    const label = name ? escapeForHtml(name) : '';
    const title = escapeForHtml(`${name ? `${name} — ` : ''}${parsed.prefix}:${parsed.local} · open in ${parsed.source}`);
    return `<a class="kg-chip kg-${tone}" href="${escapeForHtml(parsed.url)}" target="_blank"
        rel="noopener noreferrer" title="${title}" data-curie="${escapeForHtml(`${parsed.prefix}:${parsed.local}`)}"><span
        class="kg-chip-source">${escapeForHtml(parsed.source)}</span>${label ? `<span
        class="kg-chip-name">${label}</span>` : ''}<span class="kg-chip-id">${escapeForHtml(parsed.local)}</span></a>`;
}

const KG_KIND_TONES = new Set(Object.values(KG_PREFIXES).map(([kind]) => kind));

/** Chips for a list of entities, capped so a 500-row result stays a paragraph. */
function renderEntityChips(entities) {
    const shown = entities.slice(0, KG_MAX_CHIPS)
        .map(e => renderEntityChip(e.curie, e.name, e.kind)).join('');
    const rest = entities.length - KG_MAX_CHIPS;
    const more = rest > 0 ? `<span class="kg-more">+${rest} more</span>` : '';
    return `<span class="kg-chips">${shown}${more}</span>`;
}

/** Text with every known CURIE in it turned into a chip; the rest escaped. */
function renderTextWithEntities(text) {
    const source = String(text ?? '');
    let html = '';
    let last = 0;
    for (const match of source.matchAll(KG_CURIE_IN_TEXT)) {
        html += escapeForHtml(source.slice(last, match.index));
        html += renderEntityChip(match[0]);
        last = match.index + match[0].length;
    }
    return html + escapeForHtml(source.slice(last));
}

/**
 * Chips into rendered markdown. Works on marked's HTML: CURIEs in text and
 * in inline code become chips, while anything inside a link or a code
 * block is left as written.
 */
function linkifyEntities(html) {
    const parts = String(html ?? '').split(/(<[^>]*>)/);
    let skip = 0;
    let out = '';
    for (let i = 0; i < parts.length; i += 1) {
        const part = parts[i];
        if (part.startsWith('<')) {
            const tag = /^<(\/?)(a|pre)\b/i.exec(part);
            if (tag) skip = Math.max(0, skip + (tag[1] ? -1 : 1));
            const code = /^<code>$/i.test(part) && parts[i + 2] === '</code>';
            if (code && skip === 0 && parseCurie(parts[i + 1])) {
                out += renderEntityChip(parts[i + 1]);
                i += 2;
                continue;
            }
            out += part;
        } else {
            out += skip > 0 ? part : part.replace(KG_CURIE_IN_TEXT, curie => renderEntityChip(curie));
        }
    }
    return out;
}

/* Entity cards ---------------------------------------------------------- */

/*
 * Clicking a chip opens a card built from /api/kg/entity: what CROssBAR
 * knows about the node (name, synonyms, key properties) and, where the
 * source database has one, its own description. Every field is server data
 * derived from the graph and third-party APIs, so all of it is escaped.
 */

const KG_MAX_CARD_SYNONYMS = 8;

/** The card's header: source badge, name and local ID, tinted by kind. */
function renderEntityCardHeader(parsed, name) {
    return `<header class="kg-card-head"><span class="kg-chip-source">${escapeForHtml(parsed.source)}</span>
        <h3 class="kg-card-title">${escapeForHtml(name || `${parsed.prefix}:${parsed.local}`)}</h3>
        <span class="kg-chip-id">${escapeForHtml(`${parsed.prefix}:${parsed.local}`)}</span></header>`;
}

/** The link out, present in every state so the card never strands a click. */
function renderEntityCardLink(parsed) {
    return `<a class="kg-card-link" href="${escapeForHtml(parsed.url)}" target="_blank"
        rel="noopener noreferrer">Open in ${escapeForHtml(parsed.source)}</a>`;
}

/** A card that has only a status line to show: loading, or why details are missing. */
function renderEntityCardMessage(curie, message) {
    const parsed = parseCurie(curie);
    if (!parsed) return `<p class="kg-card-note">${escapeForHtml(message)}</p>`;
    return `<div class="kg-card-body kg-${parsed.kind}">${renderEntityCardHeader(parsed, '')}
        <p class="kg-card-note">${escapeForHtml(message)}</p>${renderEntityCardLink(parsed)}</div>`;
}

/** The full card for one entity as /api/kg/entity returned it. */
function renderEntityCard(card) {
    const data = card && typeof card === 'object' ? card : {};
    const parsed = parseCurie(data.id);
    if (!parsed) return renderEntityCardMessage('', 'No details for this entity.');
    const kind = entityKind(data) || parsed.kind;
    const labels = (Array.isArray(data.labels) ? data.labels : []).map(escapeForHtml).join(' · ');
    const synonyms = (Array.isArray(data.synonyms) ? data.synonyms : [])
        .slice(0, KG_MAX_CARD_SYNONYMS).map(escapeForHtml).join(', ');
    const description = typeof data.description === 'string' && data.description
        ? `<p class="kg-card-desc">${escapeForHtml(data.description)}${data.description_source
            ? ` <span class="kg-card-cite">— ${escapeForHtml(data.description_source)}</span>` : ''}</p>`
        : '';
    const facts = (Array.isArray(data.facts) ? data.facts : [])
        .filter(fact => Array.isArray(fact) && fact.length === 2)
        .map(([key, value]) => `<dt>${escapeForHtml(String(key).replace(/_/g, ' '))}</dt>
            <dd>${escapeForHtml(value)}</dd>`).join('');
    return `<div class="kg-card-body kg-${kind}">${renderEntityCardHeader(parsed, data.name)}
        ${labels ? `<p class="kg-card-labels">${labels}</p>` : ''}
        ${synonyms ? `<p class="kg-card-syn"><span>Also known as</span> ${synonyms}</p>` : ''}
        ${description}${facts ? `<dl class="kg-card-facts">${facts}</dl>` : ''}
        ${renderEntityCardLink(parsed)}</div>`;
}

/** Name columns that belong to an id column: `drug_id` + `drug_name`. */
function pairedNameColumns(columns) {
    const pairs = {};
    for (const column of columns) {
        const stem = /^(.*?)_?(id|ID|Id)$/.exec(column);
        if (!stem) continue;
        const base = stem[1];
        const partner = ['_name', '_label', '_symbol', 'Name', 'Label']
            .map(suffix => `${base}${suffix}`)
            .find(candidate => columns.includes(candidate));
        if (partner) pairs[column] = partner;
    }
    return pairs;
}

/** One cell: an entity as a chip, otherwise the plain value. */
function renderRowCell(value, name) {
    const entity = asEntity(value);
    if (entity) return renderEntityChip(entity.curie, name || entity.name, entity.kind);
    if (value === null || value === undefined) return '';
    if (typeof value === 'object') return escapeForHtml(JSON.stringify(value));
    return escapeForHtml(value);
}

/** Rows (Cypher output, a records list) as a compact table with chips. */
function renderRowsTable(rows) {
    const columns = [...new Set(rows.flatMap(row => Object.keys(row)))];
    const pairs = pairedNameColumns(columns);
    const hidden = new Set(Object.values(pairs));
    const shown = columns.filter(column => !hidden.has(column));
    const head = shown.map(c => `<th>${escapeForHtml(c)}</th>`).join('');
    const body = rows.slice(0, KG_MAX_ROWS).map(row => `<tr>${shown.map(column => {
        const name = pairs[column] ? row[pairs[column]] : '';
        return `<td>${renderRowCell(row[column], typeof name === 'string' ? name : '')}</td>`;
    }).join('')}</tr>`).join('');
    const rest = rows.length - KG_MAX_ROWS;
    const more = rest > 0 ? `<p class="kg-more">… ${rest} more rows</p>` : '';
    return `<div class="kg-rows"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>${more}</div>`;
}

/** True for a non-empty list of plain objects, the shape Cypher rows take. */
function isRowList(value) {
    return Array.isArray(value) && value.length > 0
        && value.every(item => item && typeof item === 'object' && !Array.isArray(item));
}

/** True for the handful of keys worth showing as a size rather than a count. */
function looksLikeBytes(key) {
    return /(^|_)(size|bytes|size_bytes)$/.test(String(key));
}

/** A link, but only to a scheme that cannot execute. */
function renderLink(value) {
    const text = String(value);
    if (!/^https?:\/\//i.test(text)) return null;
    const safe = escapeForHtml(text);
    return `<a href="${safe}" target="_blank" rel="noopener noreferrer"
        class="text-primary hover:underline break-all">${safe}</a>`;
}

/** One value: a link, a size, a nested block, or plain escaped text. */
function renderResultValue(key, value) {
    if (value === null || value === undefined) {
        return '<span class="text-text-muted italic">none</span>';
    }
    if (typeof value === 'boolean') {
        const tone = value ? 'text-emerald-400' : 'text-text-muted';
        return `<span class="${tone} font-mono">${value}</span>`;
    }
    if (typeof value === 'number') {
        const shown = looksLikeBytes(key) ? formatBytes(value) : String(value);
        return `<span class="font-mono result-number">${escapeForHtml(shown)}</span>`;
    }
    const entity = asEntity(value);
    if (entity) return renderEntityChip(entity.curie, entity.name, entity.kind);
    if (Array.isArray(value) && value.length > 0) {
        const entities = value.map(asEntity);
        if (entities.every(Boolean)) return renderEntityChips(entities);
    }
    if (isRowList(value)) return renderRowsTable(value);
    if (Array.isArray(value) || (typeof value === 'object')) {
        // Nested structure stays structured, indented, and still escaped.
        return `<pre class="whitespace-pre-wrap break-all font-mono text-[10px]
            text-text-subtle mt-1">${escapeForHtml(JSON.stringify(value, null, 2))}</pre>`;
    }
    const link = renderLink(value);
    if (link) return link;
    return `<span class="break-words">${renderTextWithEntities(value)}</span>`;
}

/**
 * A node's result as a table.
 *
 * Agents finish with ``final_answer({...})`` and the browser was handed
 * that dict through ``str()``, so findings arrived as an unbroken paragraph
 * of quotes and braces. This is the same data, laid out.
 */
function renderResultTable(result) {
    const entries = Object.entries(result || {});
    if (entries.length === 0) return '';

    // A table of rows needs the full width; beside a key column it overflowed.
    const rows = entries.map(([key, value]) => `
        <div class="flex ${isRowList(value) ? 'flex-col gap-1' : 'gap-3'} py-1.5 border-b border-border-subtle-inv/40 last:border-0">
            <div class="${isRowList(value) ? '' : 'w-28 '}flex-shrink-0 break-words text-[10px] font-bold uppercase
                tracking-wider text-text-muted pt-0.5">${escapeForHtml(key)}</div>
            <div class="flex-1 min-w-0 text-xs text-text-theme">
                ${renderResultValue(key, value)}</div>
        </div>
    `).join('');

    return `<div class="result-table mt-1">${rows}</div>`;
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        escapeForHtml, highlightPython, renderResultTable, renderResultValue,
        formatDuration, formatBytes, parseCurie, asEntity, renderEntityChip,
        renderEntityChips, renderTextWithEntities, linkifyEntities, renderRowsTable,
        KG_PREFIXES, renderEntityCard, renderEntityCardMessage,
    };
}
