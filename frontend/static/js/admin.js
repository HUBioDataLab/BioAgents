/* The operations console.
 *
 * Reads /api/admin, which is closed until a password opens it. The token
 * lives in sessionStorage, not localStorage: closing the tab ends the
 * session, which is the right default for a view of everyone's queries.
 *
 * Every value that reaches the DOM goes through escapeHtml. The task text in
 * these tables was typed by a visitor, and a dashboard that renders it raw
 * would hand that visitor script execution in an admin's browser.
 */

const TOKEN_KEY = 'bioagents_admin_token';

const state = {
    token: sessionStorage.getItem(TOKEN_KEY) || '',
    view: 'runs',
    rows: [],
    selected: null,
};

/* ---------- helpers ---------- */

function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (character) => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    })[character]);
}

function formatTime(seconds) {
    if (!seconds) return '—';
    const when = new Date(seconds * 1000);
    return when.toLocaleString(undefined, {
        month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
    });
}

function formatDuration(seconds) {
    if (seconds === null || seconds === undefined) return '—';
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const minutes = Math.floor(seconds / 60);
    return `${minutes}m ${Math.round(seconds % 60)}s`;
}

function formatCount(value) {
    return Number(value || 0).toLocaleString();
}

function pill(status) {
    return `<span class="pill pill-${escapeHtml(status)}">${escapeHtml(status)}</span>`;
}

async function api(path, options = {}) {
    const response = await fetch(`/api/admin${path}`, {
        ...options,
        headers: {
            ...(options.headers || {}),
            'Content-Type': 'application/json',
            Authorization: `Bearer ${state.token}`,
        },
    });
    if (response.status === 401) {
        signOut();
        throw new Error('signed out');
    }
    if (!response.ok) throw new Error(`${path} returned ${response.status}`);
    return response.json();
}

/* ---------- the lock ---------- */

async function signIn(password) {
    const response = await fetch('/api/admin/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || 'sign in failed');
    state.token = body.token;
    sessionStorage.setItem(TOKEN_KEY, body.token);
}

function signOut() {
    state.token = '';
    sessionStorage.removeItem(TOKEN_KEY);
    document.getElementById('gate').hidden = false;
    document.getElementById('shell').hidden = true;
}

function showConsole() {
    document.getElementById('gate').hidden = true;
    document.getElementById('shell').hidden = false;
    refresh();
}

/* ---------- rendering ---------- */

function renderStats(stats) {
    const cells = [
        { label: 'Runs', value: formatCount(stats.runs) },
        { label: 'Succeeded', value: formatCount(stats.ok), tone: 'is-ok' },
        { label: 'Failed', value: formatCount(stats.failed), tone: stats.failed ? 'is-bad' : '' },
        { label: 'Running', value: formatCount(stats.running), tone: stats.running ? 'is-live' : '' },
        { label: 'Mean time', value: formatDuration(stats.mean_elapsed) },
        { label: 'Tokens', value: formatCount(stats.tokens) },
        { label: 'Model calls', value: formatCount(stats.calls) },
        { label: 'Visitors', value: formatCount(stats.clients) },
    ];
    document.getElementById('statStrip').innerHTML = cells.map((cell) => `
        <div class="stat">
            <span class="stat-value ${cell.tone || ''}">${escapeHtml(cell.value)}</span>
            <span class="stat-label">${escapeHtml(cell.label)}</span>
        </div>
    `).join('');
}

function renderRuns(runs) {
    if (!runs.length) return '<p class="empty">No runs recorded yet.</p>';
    return runs.map((run) => `
        <button class="row" data-run="${escapeHtml(run.id)}" type="button"
                aria-current="${run.id === state.selected ? 'true' : 'false'}">
            <span class="row-top">
                <span class="row-task">${escapeHtml(run.task || '(no task)')}</span>
                ${pill(run.status)}
            </span>
            <span class="row-meta">
                <span>${escapeHtml(formatTime(run.started_at))}</span>
                <span>${escapeHtml(formatDuration(run.elapsed))}</span>
                <span>${escapeHtml(formatCount(run.tokens))} tok</span>
                <span>${escapeHtml(formatCount(run.node_count))} agents</span>
            </span>
        </button>
    `).join('');
}

function renderFailures(failures) {
    if (!failures.length) return '<p class="empty">Nothing has failed. That is either good news or a quiet week.</p>';
    return failures.map((failure) => `
        <button class="row" data-run="${escapeHtml(failure.run_id)}" type="button"
                aria-current="${failure.run_id === state.selected ? 'true' : 'false'}">
            <span class="row-top">
                <span class="row-task">${escapeHtml(failure.role)} · ${escapeHtml(failure.node_id)}</span>
                ${pill(failure.status)}
            </span>
            <span class="row-meta">
                <span>${escapeHtml(failure.attempts)} attempts</span>
                <span>${escapeHtml(formatTime(failure.started_at))}</span>
            </span>
            <span class="row-meta">${escapeHtml((failure.detail || '').slice(0, 160))}</span>
        </button>
    `).join('');
}

function renderClients(clients) {
    if (!clients.length) return '<p class="empty">No visitors recorded yet.</p>';
    return clients.map((client) => `
        <div class="row">
            <span class="row-top">
                <span class="row-task">${escapeHtml(client.id)}</span>
                <span class="pill pill-running">${escapeHtml(formatCount(client.runs))} runs</span>
            </span>
            <span class="row-meta">
                <span>last seen ${escapeHtml(formatTime(client.last_seen))}</span>
                <span>${escapeHtml(formatCount(client.seen))} visits</span>
            </span>
            <span class="row-meta">${escapeHtml((client.user_agent || '').slice(0, 90))}</span>
        </div>
    `).join('');
}

function renderDetail(run, events) {
    const nodes = run.nodes || [];
    const rows = nodes.map((node) => `
        <tr>
            <td>${escapeHtml(node.node_id)}</td>
            <td>${escapeHtml(node.role)}</td>
            <td>${pill(node.status)}</td>
            <td class="num">${escapeHtml(node.attempts)}</td>
            <td class="num">${escapeHtml(formatDuration(node.elapsed))}</td>
            <td class="detail-cell">${escapeHtml(node.detail || '')}</td>
        </tr>
    `).join('');

    const log = events.map((event) => {
        const stamp = new Date(event.at * 1000).toLocaleTimeString();
        return `${escapeHtml(stamp)}  <span class="log-kind">${escapeHtml(event.kind)}</span>  ${escapeHtml(event.payload || '')}`;
    }).join('\n');

    document.getElementById('detail').innerHTML = `
        <h3 class="detail-task">${escapeHtml(run.task || '(no task)')}</h3>
        <div class="kv">
            <div><span class="kv-key">Status</span><span class="kv-value">${pill(run.status)}</span></div>
            <div><span class="kv-key">Started</span><span class="kv-value">${escapeHtml(formatTime(run.started_at))}</span></div>
            <div><span class="kv-key">Elapsed</span><span class="kv-value">${escapeHtml(formatDuration(run.elapsed))}</span></div>
            <div><span class="kv-key">Tokens</span><span class="kv-value">${escapeHtml(formatCount(run.tokens))}</span></div>
            <div><span class="kv-key">Calls</span><span class="kv-value">${escapeHtml(formatCount(run.calls))}</span></div>
            <div><span class="kv-key">Agents</span><span class="kv-value">${escapeHtml(formatCount(run.node_count))}</span></div>
            <div><span class="kv-key">Session</span><span class="kv-value">${escapeHtml(run.session_id || '—')}</span></div>
            <div><span class="kv-key">Visitor</span><span class="kv-value">${escapeHtml(run.client_id || '—')}</span></div>
        </div>
        ${run.error ? `<h4 class="section-title">Error</h4><pre class="log">${escapeHtml(run.error)}</pre>` : ''}
        <h4 class="section-title">Agents</h4>
        ${nodes.length ? `<table>
            <thead><tr><th>Node</th><th>Role</th><th>Status</th><th>Tries</th><th>Time</th><th>Detail</th></tr></thead>
            <tbody>${rows}</tbody>
        </table>` : '<p class="empty">This run recorded no nodes.</p>'}
        <h4 class="section-title">Event log</h4>
        <pre class="log">${log || 'no events recorded'}</pre>
        ${run.answer ? `<h4 class="section-title">Answer</h4><pre class="log">${escapeHtml(run.answer)}</pre>` : ''}
    `;
}

/* ---------- loading ---------- */

async function refresh() {
    try {
        const [stats, payload] = await Promise.all([api('/stats'), loadView()]);
        renderStats(stats);
        document.getElementById('list').innerHTML = payload;
    } catch (error) {
        if (error.message !== 'signed out') {
            document.getElementById('list').innerHTML =
                `<p class="empty">${escapeHtml(error.message)}</p>`;
        }
    }
}

async function loadView() {
    if (state.view === 'failures') return renderFailures((await api('/failures')).failures);
    if (state.view === 'clients') return renderClients((await api('/clients')).clients);
    return renderRuns((await api('/runs?limit=100')).runs);
}

async function selectRun(runId) {
    state.selected = runId;
    document.querySelectorAll('.row[data-run]').forEach((row) => {
        row.setAttribute('aria-current', row.dataset.run === runId ? 'true' : 'false');
    });
    const [run, events] = await Promise.all([
        api(`/runs/${encodeURIComponent(runId)}`),
        api(`/runs/${encodeURIComponent(runId)}/events`),
    ]);
    renderDetail(run, events.events);
}

/* ---------- wiring ---------- */

document.getElementById('loginForm').addEventListener('submit', async (event) => {
    event.preventDefault();
    const error = document.getElementById('loginError');
    error.textContent = '';
    try {
        await signIn(document.getElementById('password').value);
        document.getElementById('password').value = '';
        showConsole();
    } catch (failure) {
        error.textContent = failure.message;
    }
});

document.getElementById('logoutButton').addEventListener('click', async () => {
    try { await api('/logout', { method: 'POST' }); } catch { /* already gone */ }
    signOut();
});

document.getElementById('refreshButton').addEventListener('click', refresh);

document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => {
        state.view = tab.dataset.view;
        document.querySelectorAll('.tab').forEach((other) => {
            other.setAttribute('aria-selected', String(other === tab));
        });
        refresh();
    });
});

document.getElementById('list').addEventListener('click', (event) => {
    const row = event.target.closest('.row[data-run]');
    if (row) selectRun(row.dataset.run);
});

// A token in sessionStorage may have expired while the tab was closed, so it
// is checked against the server rather than trusted.
(async function start() {
    if (!state.token) return;
    try {
        await api('/stats');
        showConsole();
    } catch { signOut(); }
})();
