/*
 * Rendering helpers for the run view: Python highlighting, result tables,
 * durations.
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
        return `<span class="font-mono text-amber-200/90">${escapeForHtml(shown)}</span>`;
    }
    if (Array.isArray(value) || (typeof value === 'object')) {
        // Nested structure stays structured, indented, and still escaped.
        return `<pre class="whitespace-pre-wrap break-all font-mono text-[10px]
            text-text-subtle mt-1">${escapeForHtml(JSON.stringify(value, null, 2))}</pre>`;
    }
    const link = renderLink(value);
    if (link) return link;
    return `<span class="break-words">${escapeForHtml(value)}</span>`;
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

    const rows = entries.map(([key, value]) => `
        <div class="flex gap-3 py-1.5 border-b border-border-subtle-inv/40 last:border-0">
            <div class="w-40 flex-shrink-0 text-[10px] font-bold uppercase tracking-wider
                text-text-muted pt-0.5">${escapeForHtml(key)}</div>
            <div class="flex-1 min-w-0 text-xs text-text-theme">
                ${renderResultValue(key, value)}</div>
        </div>
    `).join('');

    return `<div class="result-table mt-1">${rows}</div>`;
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        escapeForHtml, highlightPython, renderResultTable, renderResultValue,
        formatDuration, formatBytes,
    };
}
