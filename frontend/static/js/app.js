/**
 * BioAgents UI — Full Implementation
 * Multi-Agent System for Computational Biology
 */

// =====================================================
// CONFIGURATION
// =====================================================

const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const CONFIG = {
    apiBaseUrl: window.location.origin,
    wsUrl: `${wsProtocol}//${window.location.host}/ws`,
    reconnectDelay: 3000,
    maxReconnectAttempts: 5,
    storageKey: 'bioagents_sessions',
};

// How many trace lines the Reasoning tab keeps. Enough to scroll back
// through a long run, bounded so a chatty run cannot grow the DOM forever.
const REASONING_TRACE_LINES = 400;

// Shown when the server names a role this file does not know, which
// should not happen and must not be a blank panel if it does.
const UNKNOWN_AGENT = { label: 'Agent', icon: 'smart_toy', color: 'slate', description: '', category: 'Execute' };

// The seventeen roles the runtime actually schedules, grouped by the tier
// that decides which model they get. Keys are the role names the server sends
// in `agent_update`; a key that is not a real role is a panel that can never
// light up, which is what the previous roster was — thirty-one entries, of
// which fourteen named agents the rewrite removed.
const AGENTS = {
    // plan — the strong model, twice per run
    planner: { label: 'Planner', icon: 'checklist', color: 'violet', description: 'Breaking the task into nodes...', category: 'Plan' },
    replanner: { label: 'Replanner', icon: 'restart_alt', color: 'violet', description: 'Revising the plan...', category: 'Plan' },

    // execute — the strong model; these are the ones that write code
    coder: { label: 'Coder', icon: 'code', color: 'amber', description: 'Writing and running code...', category: 'Execute' },
    ml: { label: 'ML', icon: 'psychology', color: 'purple', description: 'Training a model...', category: 'Execute' },
    dl: { label: 'Deep Learning', icon: 'memory', color: 'cyan', description: 'Training a network...', category: 'Execute' },
    docking: { label: 'Docking', icon: 'hub', color: 'red', description: 'Docking ligands...', category: 'Execute' },
    structure: { label: 'Structure', icon: 'view_in_ar', color: 'orange', description: 'Working on structures...', category: 'Execute' },
    cheminformatics: { label: 'Cheminformatics', icon: 'science', color: 'teal', description: 'Working on molecules...', category: 'Execute' },
    protein_design: { label: 'Protein Design', icon: 'polymer', color: 'primary', description: 'Scoring variants...', category: 'Execute' },

    // retrieve — the cheap model; fetching is not reasoning
    retrieval: { label: 'Retrieval', icon: 'download', color: 'green', description: 'Fetching data...', category: 'Retrieve' },
    literature: { label: 'Literature', icon: 'library_books', color: 'blue', description: 'Searching papers...', category: 'Retrieve' },
    genomics: { label: 'Genomics', icon: 'genetics', color: 'lime', description: 'Working on sequences...', category: 'Retrieve' },
    mutation_db: { label: 'Mutation DB', icon: 'database', color: 'sky', description: 'Resolving variants...', category: 'Retrieve' },

    // assure — the cheap model; checking is cheaper than being wrong
    verifier: { label: 'Verifier', icon: 'fact_check', color: 'emerald', description: 'Checking the files on disk...', category: 'Assure' },
    critic: { label: 'Critic', icon: 'rule', color: 'rose', description: 'Challenging the result...', category: 'Assure' },

    // report — the mid model
    synthesizer: { label: 'Synthesizer', icon: 'summarize', color: 'pink', description: 'Writing the answer...', category: 'Report' },
    reporter: { label: 'Reporter', icon: 'description', color: 'pink', description: 'Writing up findings...', category: 'Report' },
};

// =====================================================
// STATE MANAGEMENT
// =====================================================

const state = {
    ws: null,
    isConnected: false,
    isProcessing: false,
    reconnectAttempts: 0,
    currentSessionId: null,
    clientId: (() => {
        if (!localStorage.getItem('bioagents_client_id')) {
            const raw = navigator.userAgent + screen.width + screen.height + new Date().getTimezoneOffset();
            let hash = 0;
            for (let i = 0; i < raw.length; i++) {
                const char = raw.charCodeAt(i);
                hash = ((hash << 5) - hash) + char;
                hash = hash & hash;
            }
            localStorage.setItem('bioagents_client_id', Math.abs(hash).toString(16).padStart(16, '0'));
        }
        return localStorage.getItem('bioagents_client_id');
    })(),
    sessions: [],
    messages: [],
    artifacts: [],
    codeSteps: [],
    // Panels keyed by node, because two nodes can share a role and the
    // old per-agent key let parallel siblings overwrite each other.
    codePanels: {},
    nodeStatus: {},
    codeTabShown: false,
    currentAgent: null,
    agentProgress: {},
    nglStage: null,
    currentPdbContent: null,
    settings: {
        autoScroll: true,
        notifications: true,
        advancedMode: false,
        theme: 'dark',
    },
    notifications: [],
    sidebarOpen: true,
    referenceCounter: 0,
    displayNumbers: new Map(),  // ref_id -> display number
};

// =====================================================
// REFERENCE MANAGEMENT
// =====================================================







// =====================================================
// CITATION PARSING
// =====================================================





function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}




// =====================================================
// DOM ELEMENTS
// =====================================================

const elements = {};

function cacheElements() {
    elements.chatMessages = document.getElementById('chatMessages');
    elements.welcomeState = document.getElementById('welcomeState');
    elements.queryInput = document.getElementById('queryInput');
    elements.submitBtn = document.getElementById('submitBtn');
    elements.newResearchBtn = document.getElementById('newResearchBtn');
    elements.statusDot = document.getElementById('statusDot');
    elements.statusText = document.getElementById('statusText');
    elements.projectTitle = document.getElementById('projectTitle');
    elements.agentList = document.getElementById('agentList');
    elements.structureViewer = document.getElementById('structureViewer');
    elements.viewerPlaceholder = document.getElementById('viewerPlaceholder');
    elements.viewerContainer = document.getElementById('viewerContainer');
    elements.artifactsList = document.getElementById('artifactsList');
    elements.terminalContent = document.getElementById('terminalContent');
    elements.reasoningTrace = document.getElementById('reasoningTrace');
    elements.toastContainer = document.getElementById('toastContainer');
    elements.quickChips = document.getElementById('quickChips');
    elements.recentSessions = document.getElementById('recentSessions');
    elements.sidebar = document.querySelector('aside');
    elements.mobileMenuBtn = document.querySelector('button.lg\\:hidden');
}

// =====================================================
// INITIALIZATION
// =====================================================

document.addEventListener('DOMContentLoaded', () => {
    cacheElements();
    initializeApp();
});

function initializeApp() {
    // Load saved data
    loadFromStorage();

    // Apply theme (must happen early to avoid flash)
    initTheme();

    // Initialize all components
    initInputHandlers();
    startStatusClock();
    initExampleChips();
    initTabSwitcher();
    initSidebarNavigation();
    initMobileMenu();
    initViewerControls();
    initExportSession();
    initNotifications();
    initSettings();
    initFileAttachment();
    initVoiceInput();
    initAdvancedModeToggle();
    initThemeToggle();

    // Render initial state
    renderAgentList();
    renderRecentSessions();
    renderNotificationBadge();

    // Connect WebSocket
    connectWebSocket();

    // Configure markdown
    if (typeof marked !== 'undefined') {
        marked.setOptions({ breaks: true, gfm: true });
    }

    // Auto-resize textarea
    elements.queryInput?.addEventListener('input', autoResizeTextarea);

    // Start new session if none exists
    if (!state.currentSessionId) {
        startNewSession();
    }

    logTerminal('System initialized');
    // The previous line here announced "GPU Acceleration: Ready" on every
    // load, on every machine, whether or not one existed. The sandbox is
    // asked instead.
    reportSandbox();
    logTerminal('Awaiting user input...');
}

async function reportSandbox() {
    try {
        const response = await fetch(`${CONFIG.apiBaseUrl}/api/sandbox/status`);
        const status = await response.json();
        logTerminal(`Sandbox image: ${status.image}`);
    } catch (error) {
        logTerminal('Sandbox status unavailable');
    }
}

// =====================================================
// SESSION MANAGEMENT
// =====================================================

function startNewSession() {
    const sessionId = 'session_' + Date.now();
    const session = {
        id: sessionId,
        title: 'New Research Session',
        createdAt: new Date().toISOString(),
        messages: [],
        artifacts: [],
        };

    state.currentSessionId = sessionId;
    state.messages = [];
    state.artifacts = [];  // Clear artifacts for new session
    state.codeSteps = [];
    state.codePanels = {};
    state.nodeStatus = {};
    state.codeTabShown = false;
    state.currentAgent = null;
    state.currentPdbContent = null;  // Clear loaded structure

    // Clear the 3D viewer
    if (state.nglStage) {
        state.nglStage.removeAllComponents();
    }

    // Add to sessions list
    state.sessions.unshift(session);
    if (state.sessions.length > 20) {
        state.sessions = state.sessions.slice(0, 20);
    }

    saveToStorage();
    renderRecentSessions();
    renderArtifacts();  // Re-render empty artifacts panel
    resetChatUI();

    elements.projectTitle.textContent = 'New Research Session';
    logTerminal('New session started: ' + sessionId);
}

function loadSession(sessionId) {
    const session = state.sessions.find(s => s.id === sessionId);
    if (!session) return;

    state.currentSessionId = sessionId;
    state.messages = session.messages || [];
    state.artifacts = session.artifacts || [];
    state.codeSteps = session.codeSteps || [];
    state.codePanels = session.codePanels || {};
    state.nodeStatus = {};

    elements.projectTitle.textContent = session.title;

    resetChatUI();
    renderAllMessages();

    renderArtifacts();
    renderCodePanels();
    renderRecentSessions();

    showToast('Session loaded', 'success');
    logTerminal('Loaded session: ' + session.title);
}

function saveCurrentSession() {
    const session = state.sessions.find(s => s.id === state.currentSessionId);
    if (session) {
        session.messages = state.messages;
        session.artifacts = state.artifacts;
        session.codeSteps = state.codeSteps;
        session.codePanels = state.codePanels;

        // Update title from first user message
        if (state.messages.length > 0) {
            const firstUserMsg = state.messages.find(m => m.role === 'user');
            if (firstUserMsg) {
                session.title = firstUserMsg.content.substring(0, 40) + (firstUserMsg.content.length > 40 ? '...' : '');
            }
        }

        saveToStorage();
        renderRecentSessions();
    }
}

function deleteSession(sessionId) {
    state.sessions = state.sessions.filter(s => s.id !== sessionId);
    saveToStorage();
    renderRecentSessions();

    if (sessionId === state.currentSessionId) {
        startNewSession();
    }

    showToast('Session deleted', 'success');
}

// =====================================================
// STORAGE
// =====================================================

function saveToStorage() {
    try {
        const data = {
            sessions: state.sessions,
            currentSessionId: state.currentSessionId,
            settings: state.settings,
        };
        localStorage.setItem(CONFIG.storageKey, JSON.stringify(data));
    } catch (e) {
        console.error('Storage save error:', e);
    }
}

function loadFromStorage() {
    try {
        const data = localStorage.getItem(CONFIG.storageKey);
        if (data) {
            const parsed = JSON.parse(data);
            state.sessions = parsed.sessions || [];
            state.currentSessionId = parsed.currentSessionId;
            state.settings = { ...state.settings, ...parsed.settings };
            // Model selection belongs to the server, including for existing clients.
            const oldModelKeys = ['llmProvider', 'llmModel', 'llmSelectionExplicit'];
            if (oldModelKeys.some(key => key in state.settings)) {
                oldModelKeys.forEach(key => delete state.settings[key]);
                saveToStorage();
            }
            // An older client offered to keep API keys in localStorage and
            // sent them with every query. The server has never read them, so
            // they bought nothing and sat in storage any XSS could read.
            // Delete what it stored rather than carrying it forward.
            if ('apiKeys' in state.settings) {
                delete state.settings.apiKeys;
                saveToStorage();
            }

            // Load current session data (but NOT artifacts - they should be regenerated)
            const session = state.sessions.find(s => s.id === state.currentSessionId);
            if (session) {
                state.messages = session.messages || [];
                state.artifacts = [];  // Don't load old artifacts
                        }
        }
    } catch (e) {
        console.error('Storage load error:', e);
    }
}

// =====================================================
// WEBSOCKET CONNECTION
// =====================================================

function connectWebSocket() {
    try {
        state.ws = new WebSocket(CONFIG.wsUrl);

        state.ws.onopen = () => {
            state.isConnected = true;
            state.reconnectAttempts = 0;
            updateStatus('ready');
            logTerminal('WebSocket connected');
            addNotification('Connected to server', 'success');
        };

        state.ws.onclose = () => {
            state.isConnected = false;
            updateStatus('disconnected');
            logTerminal('WebSocket disconnected');

            if (state.reconnectAttempts < CONFIG.maxReconnectAttempts) {
                state.reconnectAttempts++;
                logTerminal(`Reconnecting... (attempt ${state.reconnectAttempts})`);
                setTimeout(connectWebSocket, CONFIG.reconnectDelay);
            }
        };

        state.ws.onerror = (error) => {
            console.error('WebSocket error:', error);
            updateStatus('error');
        };

        state.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                handleMessage(data);
            } catch (e) {
                console.error('Parse error:', e);
            }
        };
    } catch (error) {
        console.error('WebSocket error:', error);
        updateStatus('rest');
        logTerminal('Falling back to REST API');
    }
}

function handleMessage(data) {
    switch (data.type) {
        case 'agent_update':
            setActiveAgent(data.agent, data.progress);
            break;
        case 'message':
            addAssistantMessage(data.content, data.agent, data.result);
            break;
        case 'reasoning':
            addReasoning(data);
            break;
        case 'node_status':
            updateNodeStatus(data);
            break;
        case 'artifact':
            addArtifact(data.artifact);
            break;
        case 'complete':
            handleComplete();
            break;
        case 'error':
            handleError(data.message);
            break;
        case 'log':
            logTerminal(data.message);
            break;
        case 'code_execution':
            recordCodePanel(data);
            break;
        case 'steering_received':
            updateSteeringBannerStatus(data.content);
            break;
    }
}

/*
 * The code panel.
 *
 * It used to take one agent's steps and write them over the whole list, so
 * two nodes running in parallel each erased the other and the panel showed
 * whichever had spoken most recently. Panels are now kept per node and all
 * of them are rendered.
 */
function recordCodePanel(frame) {
    const nodeId = frame.node_id || frame.agent || 'node';
    state.codePanels = state.codePanels || {};
    state.codePanels[nodeId] = {
        nodeId,
        agent: frame.agent,
        steps: frame.steps || [],
    };
    state.codeSteps = frame.steps || [];
    renderCodePanels();
}

/*
 * Cells, by node and step, so the expand button has the source to show
 * without round-tripping it through the DOM it already rendered.
 */
const codeByToken = new Map();

/* A cell at full width. The panel it lives in is 250px wide; cells are not. */
function openCodeModal(token) {
    const code = codeByToken.get(token);
    if (!code) return;

    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm p-4';
    modal.innerHTML = `
        <div class="code-modal bg-surface-dark border border-border-subtle-inv rounded-xl w-full max-w-5xl max-h-[85vh] flex flex-col shadow-2xl">
            <div class="flex items-center gap-3 px-4 py-3 border-b border-border-subtle-inv">
                <span class="material-symbols-outlined text-[16px] text-primary">code</span>
                <span class="text-xs font-bold text-text-theme">${escapeHtml(token)}</span>
                <div class="flex-1"></div>
                <button class="copy-code text-[10px] px-2 py-1 rounded border border-border-subtle-inv text-text-muted hover:text-text-theme">Copy</button>
                <button class="close-modal text-text-muted hover:text-text-theme" aria-label="Close">
                    <span class="material-symbols-outlined text-[18px]">close</span>
                </button>
            </div>
            <div class="overflow-auto p-4 font-mono">
                <pre><code class="language-python">${highlightPython(code)}</code></pre>
            </div>
        </div>
    `;
    modal.addEventListener('click', (event) => {
        if (event.target === modal || event.target.closest('.close-modal')) modal.remove();
    });
    modal.querySelector('.copy-code')?.addEventListener('click', async () => {
        try {
            await navigator.clipboard.writeText(code);
            showToast('Code copied', 'success');
        } catch {
            showToast('Could not copy', 'error');
        }
    });
    document.body.appendChild(modal);
}

function renderCodePanels() {
    const list = document.getElementById('codeExecutionList');
    if (!list) return;

    const panels = Object.values(state.codePanels || {});
    if (panels.length === 0) {
        list.innerHTML = `
            <div class="text-center py-6 text-text-subtle text-xs">
                <span class="material-symbols-outlined text-2xl text-border-dark mb-2 block">terminal</span>
                No code executed yet
            </div>
        `;
        return;
    }

    codeByToken.clear();
    list.innerHTML = panels.map(renderOnePanel).join('');
    list.querySelectorAll('[data-code-token]').forEach(button => {
        button.addEventListener('click', () => openCodeModal(button.dataset.codeToken));
    });

    // The tab is switched to once, when the first cell arrives. It used to
    // be clicked on every frame, which pulled the tab back from under
    // anyone who had gone to look at the artifacts.
    if (!state.codeTabShown) {
        state.codeTabShown = true;
        document.querySelector('.tab-btn[data-tab="code"]')?.click();
    }
}

function renderOnePanel(panel) {
    const agent = AGENTS[panel.agent] || { ...UNKNOWN_AGENT, label: panel.agent || UNKNOWN_AGENT.label };
    const colorClass = getColorClass(agent.color);
    const status = (state.nodeStatus || {})[panel.nodeId];

    const header = `
        <div class="flex items-center gap-2 px-1 pb-2 pt-1 sticky top-0 bg-surface-darker/95 backdrop-blur z-10">
            <span class="text-[10px] font-bold ${colorClass.bg} ${colorClass.text} px-2 py-0.5 rounded border ${colorClass.border}">
                ${escapeHtml(agent.label.toUpperCase())}</span>
            <span class="text-[10px] font-mono text-text-muted">${escapeHtml(panel.nodeId)}</span>
            ${renderStatusPill(status, panel.nodeId)}
        </div>
    `;

    const steps = (panel.steps || []).map(step => {
        let contentHtml = '';

        if (step.thought) {
            contentHtml += `
                <div class="mb-3">
                    <p class="text-[9px] font-bold text-text-muted uppercase tracking-widest mb-1.5">Reasoning</p>
                    <div class="bg-surface-dark/50 rounded-lg p-3 border border-border-subtle-inv text-xs text-text-theme leading-relaxed whitespace-pre-wrap">${escapeHtml(step.thought)}</div>
                </div>
            `;
        }

        if (step.code) {
            // The code is kept on the element rather than in the handler so
            // that expanding it cannot re-escape or re-highlight a string
            // that has already been through both.
            const token = `${panel.nodeId}:${step.step}`;
            codeByToken.set(token, step.code);
            contentHtml += `
                <div class="mb-3">
                    <p class="text-[9px] font-bold text-text-muted uppercase tracking-widest mb-1.5">Generated Code</p>
                    <div class="code-block bg-overlay rounded-lg p-3 border border-border-subtle-inv font-mono text-[11px]">
                        <button class="code-expand text-text-muted hover:text-primary bg-surface-dark/90 rounded px-1 py-0.5 border border-border-subtle-inv"
                                data-code-token="${escapeHtml(token)}" title="Open full width" aria-label="Open code full width">
                            <span class="material-symbols-outlined text-[13px] align-middle">open_in_full</span>
                        </button>
                        <pre><code class="language-python">${highlightPython(step.code)}</code></pre>
                    </div>
                </div>
            `;
        }

        if (step.output) {
            contentHtml += `
                <div class="mb-3">
                    <p class="text-[9px] font-bold text-text-muted uppercase tracking-widest mb-1.5">Standard Output</p>
                    <div class="bg-surface-darker/80 rounded-lg p-3 border border-border-subtle-inv font-mono text-[11px] text-emerald-400/90 overflow-x-auto whitespace-pre-wrap break-words">${escapeHtml(step.output)}</div>
                </div>
            `;
        }

        return `
            <div class="p-4 rounded-xl bg-surface-dark border border-border-subtle-inv animate-fadeIn mb-2">
                <div class="flex items-center gap-2 mb-3">
                    <div class="h-6 w-6 rounded-full ${colorClass.bg} flex items-center justify-center border ${colorClass.border}">
                        <span class="text-[10px] font-bold ${colorClass.text}">${step.step}</span>
                    </div>
                    <span class="text-[11px] font-bold text-text-theme uppercase tracking-tight">Step ${step.step}</span>
                </div>
                ${contentHtml}
            </div>
        `;
    }).join('');

    return `<div class="mb-5">${header}${steps}</div>`;
}

function renderStatusPill(status, nodeId) {
    if (!status) return '';
    if (status.state === 'thinking') {
        // The clock inside is ticked in place by startStatusClock; the panel
        // itself is not redrawn, because redrawing it once a second would
        // throw away the reader's scroll position and their text selection.
        return `<span class="status-pill thinking text-[10px] px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
            <span class="dot"></span>thinking <span class="thinking-clock" data-node="${escapeHtml(nodeId)}">${escapeHtml(thinkingFor(status))}</span></span>`;
    }
    if (status.state === 'running') {
        return `<span class="text-[10px] px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">running</span>`;
    }
    if (status.state === 'done') {
        return `<span class="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">done</span>`;
    }
    if (status.state === 'failed') {
        return `<span class="text-[10px] px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">failed</span>`;
    }
    return '';
}

/*
 * Whether a node is alive.
 *
 * A node waiting on the model and a node whose interpreter has died look
 * identical from here: both are silent. The runtime now says which, and
 * this keeps a clock on the wait so a stall is visible as it happens
 * rather than inferred afterwards from a container's CPU.
 */
function updateNodeStatus(frame) {
    const nodeId = frame.node_id;
    if (!nodeId) return;
    state.nodeStatus = state.nodeStatus || {};
    const previous = state.nodeStatus[nodeId] || {};
    state.nodeStatus[nodeId] = {
        state: frame.state,
        step: frame.step ?? previous.step,
        agent: frame.agent || previous.agent,
        since: frame.state === 'thinking' ? Date.now() : null,
        lastCall: frame.elapsed_sec ?? previous.lastCall,
    };

    if (frame.state === 'running' && frame.elapsed_sec != null) {
        logTerminal(`${frame.agent || nodeId}: model replied in ${formatDuration(frame.elapsed_sec)}`);
    }
    renderNodeStatusStrip();
    renderCodePanels();
}

/* The live strip: every node in the plan and what it is doing right now. */
function renderNodeStatusStrip() {
    const strip = document.getElementById('nodeStatusStrip');
    if (!strip) return;
    const entries = Object.entries(state.nodeStatus || {});
    if (entries.length === 0) {
        strip.innerHTML = '';
        strip.classList.add('hidden');
        return;
    }
    strip.classList.remove('hidden');
    strip.innerHTML = entries.map(([nodeId, status]) => {
        const agent = AGENTS[status.agent] || UNKNOWN_AGENT;
        const colorClass = getColorClass(agent.color);
        return `
            <div class="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-surface-dark border border-border-subtle-inv">
                <span class="h-1.5 w-1.5 rounded-full ${status.state === 'thinking' ? 'bg-amber-400 animate-pulse' : status.state === 'done' ? 'bg-emerald-400' : status.state === 'failed' ? 'bg-rose-400' : 'bg-sky-400'}"></span>
                <span class="text-[10px] font-mono ${colorClass.text}">${escapeHtml(nodeId)}</span>
                ${status.step ? `<span class="text-[9px] text-text-muted">step ${escapeHtml(status.step)}</span>` : ''}
            </div>
        `;
    }).join('');
}

/** How long this node has been waiting on the model. */
function thinkingFor(status) {
    if (!status || !status.since) return '';
    return formatDuration((Date.now() - status.since) / 1000);
}

/*
 * Tick the thinking clocks once a second, so a stall is visibly a stall
 * rather than something inferred afterwards from a container's CPU.
 *
 * Only the clock spans are touched. Redrawing the panels on a timer would
 * reset the scroll position and drop any selection every second, which
 * makes the code unreadable in a different way from the one being fixed.
 */
function startStatusClock() {
    setInterval(() => {
        document.querySelectorAll('.thinking-clock').forEach(span => {
            const status = (state.nodeStatus || {})[span.dataset.node];
            if (status && status.state === 'thinking') {
                span.textContent = thinkingFor(status);
            }
        });
    }, 1000);
}


function handleComplete() {
    setProcessingState(false);
    setActiveAgent(null);
    // Nothing is thinking once the run is over; a pill left pulsing says
    // otherwise and is the exact confusion this was built to remove.
    Object.values(state.nodeStatus || {}).forEach(status => {
        if (status.state === 'thinking' || status.state === 'running') status.state = 'done';
    });
    renderNodeStatusStrip();
    renderCodePanels();
    saveCurrentSession();
    addNotification('Query completed', 'success');
    logTerminal('Processing complete');
}

function handleError(message) {
    showToast(message, 'error');
    setProcessingState(false);
    addNotification('Error: ' + message, 'error');
    logTerminal('ERROR: ' + message);
}

// =====================================================
// INPUT HANDLERS
// =====================================================

function initInputHandlers() {
    elements.submitBtn?.addEventListener('click', handleSubmit);

    elements.queryInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSubmit();
        }
    });

    elements.newResearchBtn?.addEventListener('click', () => {
        if (state.messages.length > 0) {
            if (confirm('Start a new session? Current session will be saved.')) {
                saveCurrentSession();
                startNewSession();
            }
        } else {
            startNewSession();
        }
    });
}

async function handleSubmit() {
    const query = elements.queryInput.value.trim();
    if (!query) return;

    // If agents are already processing, send as steering message instead
    if (state.isProcessing) {
        handleSteer(query);
        return;
    }

    elements.queryInput.value = '';
    autoResizeTextarea();

    // Hide welcome state and quick chips
    const welcomeEl = document.getElementById('welcomeState');
    if (welcomeEl) welcomeEl.remove();
    elements.quickChips?.classList.add('hidden');

    addUserMessage(query);
    setProcessingState(true);
    logTerminal(`Query: "${query.substring(0, 50)}${query.length > 50 ? '...' : ''}"`);

    try {
        if (state.isConnected && state.ws?.readyState === WebSocket.OPEN) {
            state.ws.send(JSON.stringify({ type: 'query', content: query, session_id: state.currentSessionId, client_id: state.clientId }));
        } else {
            await sendQueryViaRest(query);
        }
    } catch (error) {
        console.error('Query error:', error);
        handleError('Failed to send query: ' + error.message);
    }
}

function handleSteer(steeringText) {
    if (!steeringText || !state.isProcessing) return;

    // Clear input
    elements.queryInput.value = '';
    autoResizeTextarea();

    if (state.isConnected && state.ws?.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: 'steer', content: steeringText }));
        addSteeringBanner(steeringText);
        logTerminal(`Steering: "${steeringText.substring(0, 50)}${steeringText.length > 50 ? '...' : ''}"`);
    } else {
        showToast('Steering requires a WebSocket connection. Reconnecting...', 'warning');
        logTerminal('Steering failed — not connected via WebSocket');
    }
}

async function sendQueryViaRest(query) {
    logTerminal('Using REST API fallback');

    // The server reads `content` and `session_id`, as the socket does. This
    // sent `{ query }`, so the run it started was asked an empty question in
    // a fresh session the panel could not then download from.
    const response = await fetch(`${CONFIG.apiBaseUrl}/api/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: query, session_id: state.currentSessionId }),
    });

    if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
    }

    // One JSON document, not a stream: this used to scan the body for SSE
    // `data:` lines the endpoint has never written, found none, and ended
    // the run with nothing on screen.
    const result = await response.json();
    addAssistantMessage(result.answer || '', 'synthesizer');
    (result.artifacts || []).forEach(addArtifact);
    handleComplete();
}

function autoResizeTextarea() {
    const el = elements.queryInput;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 150) + 'px';
}

// =====================================================
// FILE ATTACHMENT
// =====================================================

function initFileAttachment() {
    const attachBtn = document.querySelector('button[title="Attach File"]');
    if (!attachBtn) return;

    // Create hidden file input
    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = '.pdb,.fasta,.fa,.csv,.json,.txt,.pdf,.xlsx,.tsv';
    fileInput.style.display = 'none';
    fileInput.id = 'fileInput';
    document.body.appendChild(fileInput);

    attachBtn.addEventListener('click', () => {
        fileInput.click();
    });

    const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10MB

    fileInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        if (file.size > MAX_FILE_SIZE) {
            showToast(`File too large: ${file.name} (${(file.size / 1024 / 1024).toFixed(1)}MB). Maximum size is 10MB.`, 'error');
            fileInput.value = '';
            return;
        }

        try {
            showToast(`Uploading: ${file.name}...`, 'info');
            logTerminal(`Uploading file: ${file.name}`);

            const formData = new FormData();
            formData.append('file', file);

            const uploadUrl = state.currentSessionId
                ? `${CONFIG.apiBaseUrl}/api/upload?session_id=${encodeURIComponent(state.currentSessionId)}`
                : `${CONFIG.apiBaseUrl}/api/upload`;

            const response = await fetch(uploadUrl, {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error(`Upload failed: ${response.statusText}`);
            }

            const data = await response.json();
            if (!state.currentSessionId && data.session_id) {
                state.currentSessionId = data.session_id;
            }

            const ext = file.name.split('.').pop().toLowerCase();
            const relativePath = data.path || file.name;
            const workspacePath = `/workspace/${relativePath}`;

            let prompt = '';
            if (ext === 'pdb') {
                prompt = `I have uploaded a PDB structure: ${file.name}\nPath: ${workspacePath}\n\nPlease analyze this structure.`;
                // Also try to load it in the viewer
                const content = await file.text();
                loadStructure(content);
            } else if (ext === 'pdf') {
                prompt = `I have uploaded a PDF document: ${file.name}\nPath: ${workspacePath}\n\nPlease read the PDF from "${workspacePath}" in Python, analyze its contents, and provide a summary of the key findings, methods, and results.`;
            } else if (ext === 'csv' || ext === 'xlsx' || ext === 'tsv') {
                prompt = `I have uploaded a dataset: ${file.name}\nPath: ${workspacePath}\n\nPlease load this data and perform analysis/modeling.`;
            } else if (ext === 'fasta' || ext === 'fa') {
                const content = await file.text();
                prompt = `I have uploaded a FASTA sequence: ${file.name}\nPath: ${workspacePath}\n\nContent:\n\`\`\`\n${content}\n\`\`\``;
            } else {
                prompt = `I have uploaded a file: ${file.name}\nPath: ${workspacePath}\n\nPlease process this file.`;
            }

            elements.queryInput.value = prompt;
            autoResizeTextarea();
            showToast(`File uploaded successfully: ${file.name}`, 'success');
            logTerminal(`File uploaded to: ${workspacePath}`);

            // Add to artifacts list so user can see it
            addArtifact({
                name: data.name || file.name,
                path: relativePath,
                type: data.type || ext,
                size: data.size ?? file.size,
                isUpload: true
            });

        } catch (error) {
            console.error('Upload error:', error);
            showToast('Failed to upload file: ' + error.message, 'error');
        }

        fileInput.value = '';
    });
}

// =====================================================
// VOICE INPUT
// =====================================================

function initVoiceInput() {
    const voiceBtn = document.querySelector('button[title="Voice Input"]');
    if (!voiceBtn) return;

    let recognition = null;
    let isListening = false;

    // Check for browser support
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
        voiceBtn.addEventListener('click', () => {
            showToast('Voice input not supported in this browser', 'warning');
        });
        return;
    }

    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = 'en-US';

    recognition.onstart = () => {
        isListening = true;
        voiceBtn.classList.add('text-primary', 'animate-pulse');
        voiceBtn.classList.remove('text-text-subtle');
        logTerminal('Voice input active...');
    };

    recognition.onend = () => {
        isListening = false;
        voiceBtn.classList.remove('text-primary', 'animate-pulse');
        voiceBtn.classList.add('text-text-subtle');
    };

    recognition.onresult = (event) => {
        const transcript = Array.from(event.results)
            .map(result => result[0].transcript)
            .join('');

        elements.queryInput.value = transcript;
        autoResizeTextarea();
    };

    recognition.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        showToast('Voice recognition error', 'error');
        isListening = false;
        voiceBtn.classList.remove('text-primary', 'animate-pulse');
        voiceBtn.classList.add('text-text-subtle');
    };

    voiceBtn.addEventListener('click', () => {
        if (isListening) {
            recognition.stop();
        } else {
            recognition.start();
        }
    });
}

// =====================================================
// MESSAGES
// =====================================================

function addUserMessage(content) {
    const message = { role: 'user', content, timestamp: new Date().toISOString() };
    state.messages.push(message);
    renderUserMessage(message);
    scrollToBottom();
    saveCurrentSession();
}

function addSteeringBanner(steeringText) {
    const bannerId = 'steering-' + Date.now();
    const time = new Date().toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const html = `
        <div id="${bannerId}" class="flex gap-3 animate-fadeIn steering-banner">
            <div class="h-8 w-8 rounded-full bg-amber-900/60 flex-shrink-0 flex items-center justify-center border border-amber-600/40">
                <span class="material-symbols-outlined text-amber-400 text-[16px]">navigation</span>
            </div>
            <div class="max-w-[80%] flex flex-col gap-1">
                <div class="bg-amber-900/20 border border-amber-600/30 text-amber-100 px-4 py-2.5 rounded-2xl rounded-tl-none text-sm">
                    <div class="flex items-center gap-2 mb-1">
                        <span class="text-[10px] font-bold text-amber-400 uppercase tracking-wider">Steering</span>
                        <span data-testid="steering-status" class="steering-status text-[10px] text-amber-500/70 italic">sending...</span>
                    </div>
                    <p class="whitespace-pre-wrap text-amber-50">${escapeHtml(steeringText)}</p>
                </div>
                <span class="text-[10px] text-text-muted font-mono">${time}</span>
            </div>
        </div>
    `;
    elements.chatMessages.insertAdjacentHTML('beforeend', html);
    scrollToBottom();
    logTerminal('Steering prompt sent to agents');
}

function updateSteeringBannerStatus(content) {
    const banners = document.querySelectorAll('.steering-banner .steering-status');
    if (banners.length > 0) {
        // Update the last banner (most recently sent)
        const lastBanner = banners[banners.length - 1];
        lastBanner.textContent = 'applied';
        lastBanner.classList.remove('text-amber-500/70', 'italic');
        lastBanner.classList.add('text-emerald-400', 'font-bold');
    }
    logTerminal('Steering prompt applied by agents');
}

// Outside advanced mode the stream shows the question and the answer, and
// keeps the per-node chatter in the Code and Reasoning tabs. These are the
// roles that write the answer; the server names one of them on the `answer`
// frame, and a mismatch here means the run's one visible result never
// appears. A test checks the two lists against each other.
const ANSWER_ROLES = ['synthesizer', 'reporter'];

function shouldShowMessage(message) {
    if (message.role === 'user') return true;
    if (state.settings.advancedMode) return true;
    return message.role === 'assistant' && ANSWER_ROLES.includes(message.agent);
}

function addAssistantMessage(content, agent = null, result = null) {
    const message = {
        role: 'assistant',
        content,
        agent,
        result,
        timestamp: new Date().toISOString(),
    };
    state.messages.push(message);
    if (shouldShowMessage(message)) {
        renderAssistantMessage(message);
        scrollToBottom();
    }
}



function renderUserMessage(message) {
    const time = formatTime(new Date(message.timestamp));
    const html = `
        <div class="flex flex-row-reverse gap-3 animate-fadeIn">
            <div class="h-8 w-8 rounded-full bg-hover-bg-strong flex-shrink-0 flex items-center justify-center border border-border-theme">
                <span class="material-symbols-outlined text-text-theme text-[16px]">person</span>
            </div>
            <div class="max-w-[80%] flex flex-col items-end gap-1">
                <div class="bg-primary/20 border border-primary/20 text-text-theme px-4 py-3 rounded-2xl rounded-tr-none text-sm leading-relaxed">
                    <p class="whitespace-pre-wrap">${escapeHtml(message.content)}</p>
                </div>
                <span class="text-[10px] text-text-muted font-mono">${time}</span>
            </div>
        </div>
    `;
    elements.chatMessages.insertAdjacentHTML('beforeend', html);
}

function renderAssistantMessage(message) {
    // Not AGENTS.supervisor: there is no such role, so an unknown agent
    // read `undefined.color` and took the whole message down with it.
    const agent = AGENTS[message.agent] || UNKNOWN_AGENT;
    const colorClass = getColorClass(agent.color);
    const time = formatTime(new Date(message.timestamp));

    // A result that is data is laid out as data. Agents finish with
    // final_answer({...}) and this arrived as an unbroken paragraph of
    // quotes and braces, which is a table that has been destroyed.
    let contentHtml;
    if (message.result && Object.keys(message.result).length > 0) {
        contentHtml = renderResultTable(message.result);
    } else if (typeof marked !== 'undefined') {
        contentHtml = linkifyEntities(marked.parse(message.content));
    } else {
        contentHtml = renderTextWithEntities(message.content);
    }

    const html = `
        <div class="flex gap-3 animate-fadeIn" data-testid="message" data-agent="${escapeHtml(message.agent || '')}">
            <div class="h-8 w-8 rounded-full ${colorClass.bg} flex-shrink-0 flex items-center justify-center border ${colorClass.border} shadow-lg">
                <span class="material-symbols-outlined ${colorClass.text} text-[16px]">${agent.icon}</span>
            </div>
            <div class="max-w-[85%] flex flex-col items-start gap-1 min-w-0">
                <div class="flex items-center gap-2 mb-1">
                    <span class="text-[10px] font-bold ${colorClass.bg} ${colorClass.text} px-2 py-0.5 rounded border ${colorClass.border}">${agent.label.toUpperCase()}</span>
                </div>
                <div class="bg-surface-dark border border-border-subtle-inv text-text-theme px-4 py-3 rounded-2xl rounded-tl-none text-sm leading-relaxed message-content overflow-x-auto max-w-full">
                    ${contentHtml}
                </div>
                <span class="text-[10px] text-text-muted font-mono">${time}</span>
            </div>
        </div>
    `;
    elements.chatMessages.insertAdjacentHTML('beforeend', html);

}



// ---------------------------------------------------------------------------
// Tool Approval UI
// ---------------------------------------------------------------------------









// ---------------------------------------------------------------------------
// Tool Policy Stats
// ---------------------------------------------------------------------------


function renderAllMessages() {
    if (!elements.chatMessages) return;

    elements.chatMessages.innerHTML = '';

    if (state.messages.length === 0) {
        resetChatUI();
        return;
    }

    state.messages.forEach(msg => {
        if (!shouldShowMessage(msg)) return;
        switch (msg.role) {
            case 'user':
                renderUserMessage(msg);
                break;
            case 'assistant':
                renderAssistantMessage(msg);
                break;
        }
    });

    scrollToBottom();
}

function scrollToBottom() {
    if (state.settings.autoScroll && elements.chatMessages) {
        elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    }
}

function resetChatUI() {
    if (!elements.chatMessages) return;

    elements.chatMessages.innerHTML = `
        <div class="flex flex-col items-center justify-center flex-1 min-h-[300px] text-center px-4" id="welcomeState">
            <div class="mb-6 p-4 rounded-full bg-primary/5 border border-primary/20 shadow-[0_0_30px_rgba(7,182,213,0.1)]">
                <span class="material-symbols-outlined text-4xl text-primary">genetics</span>
            </div>
            <h1 class="text-2xl md:text-3xl font-bold text-text-theme mb-3 tracking-tight">What research problem<br/>are we solving today?</h1>
            <p class="text-text-subtle text-sm max-w-md font-light">Deploy multi-agent swarms for protein folding, docking simulations, and literature review.</p>
        </div>
    `;

    elements.quickChips?.classList.remove('hidden');
    renderAgentList();
    renderArtifacts();

    // Clear code execution
    const codeList = document.getElementById('codeExecutionList');
    if (codeList) {
        codeList.innerHTML = `
            <div class="text-center py-6 text-text-subtle text-xs">
                <span class="material-symbols-outlined text-2xl text-border-dark mb-2 block">terminal</span>
                No code executed yet
            </div>
        `;
    }
}

// =====================================================
// AGENTS
// =====================================================

function renderAgentList() {
    if (!elements.agentList) return;

    const html = Object.entries(AGENTS).map(([id, agent]) => {
        const isActive = state.currentAgent === id;
        const progress = state.agentProgress[id] || 0;
        const colorClass = getColorClass(agent.color);

        if (isActive) {

            return `
                <div class="relative flex flex-col gap-2 p-4 rounded-xl border border-primary/50 bg-primary/5 shadow-[0_0_20px_rgba(7,182,213,0.1)] transition-all duration-300">
                    <div class="absolute top-4 right-4 h-2 w-2">
                        <span class="animate-ping absolute inline-flex h-full w-full rounded-full bg-primary opacity-75"></span>
                        <span class="relative inline-flex rounded-full h-2 w-2 bg-primary"></span>
                    </div>
                    <div class="flex items-center gap-2">
                        <span class="material-symbols-outlined text-primary text-[20px]">${agent.icon}</span>
                        <span class="text-sm font-bold text-text-theme">${agent.label}</span>
                    </div>
                    <div class="h-1.5 w-full bg-hover-bg-strong rounded-full overflow-hidden">
                        <div class="h-full bg-primary transition-all duration-500" style="width: ${progress || 50}%"></div>
                    </div>
                    <p class="text-xs text-primary font-medium">${agent.description}</p>
                    <div class="flex gap-2 mt-1">
                        <span class="text-[10px] font-mono text-text-subtle bg-hover-bg px-1.5 py-0.5 rounded border border-border-subtle-inv">CPU: ${Math.floor(Math.random() * 30 + 60)}%</span>
                    </div>
                </div>
            `;
        } else {
            return `
                <div class="flex flex-col gap-2 p-3 rounded-lg border border-border-theme bg-surface-dark opacity-80 hover:opacity-100 transition-opacity">
                    <div class="flex justify-between items-start">
                        <div class="flex items-center gap-2">
                            <span class="material-symbols-outlined text-text-subtle text-[18px]">${agent.icon}</span>
                            <span class="text-sm font-semibold text-text-theme">${agent.label}</span>
                        </div>
                        <span class="text-[10px] bg-hover-bg-strong text-text-subtle px-1.5 py-0.5 rounded">IDLE</span>
                    </div>
                    <p class="text-xs text-text-muted">Waiting...</p>
                </div>
            `;
        }
    }).join('');

    elements.agentList.innerHTML = html;
}

function setActiveAgent(agentId, progress = 50) {
    state.currentAgent = agentId;
    if (agentId) {
        state.agentProgress[agentId] = progress;
    }
    renderAgentList();

    if (agentId) {
        const agent = AGENTS[agentId] || { ...UNKNOWN_AGENT, label: agentId || UNKNOWN_AGENT.label };
        updateStatus('processing');
        logTerminal(`Agent: ${agent.label} activated`);
    }
}

// =====================================================
// ARTIFACTS
// =====================================================

function addArtifact(artifact) {
    // Avoid duplicates by exact path when both have a path, or by name when
    // neither carries a path. Distinct files (such as receptor_raw.pdb and
    // receptor_clean.pdb, or same basename in different subdirectories) are
    // never collapsed together.
    const isDuplicate = state.artifacts.some(a => {
        if (a.path && artifact.path) return a.path === artifact.path;
        if (!a.path && !artifact.path) return Boolean(a.name && a.name === artifact.name);
        return false;
    });

    if (!isDuplicate) {
        state.artifacts.push(artifact);
        renderArtifacts();
        const action = artifact.isUpload ? 'Uploaded' : 'Generated';
        addNotification(`${action}: ${artifact.name}`, 'success');
        logTerminal(`${action}: ${artifact.name}`);

        // The first structure a run produces goes straight into the viewer.
        // Listing a protein in a panel beside an empty 3D pane, and waiting
        // to be asked, is not what the pane is for.
        if (artifact.type === 'pdb' && !artifact.isUpload && !state.currentPdbContent) {
            loadStructureArtifact(artifact);
        }
    }
}

function renderArtifacts() {
    if (!elements.artifactsList) return;

    if (state.artifacts.length === 0) {
        elements.artifactsList.innerHTML = `
            <div class="text-center py-8 text-text-subtle text-xs">
                <span class="material-symbols-outlined text-3xl text-border-dark mb-2 block">folder_off</span>
                No artifacts generated yet
            </div>
        `;
        return;
    }

    // Group artifacts by type
    const grouped = {};
    state.artifacts.forEach(a => {
        const type = a.type || 'other';
        if (!grouped[type]) grouped[type] = [];
        grouped[type].push(a);
    });

    // Priority order for display
    const typeOrder = ['pdb', 'md', 'csv', 'json', 'fasta', 'py', 'png', 'jpg', 'txt'];
    const sortedTypes = Object.keys(grouped).sort((a, b) => {
        const aIdx = typeOrder.indexOf(a);
        const bIdx = typeOrder.indexOf(b);
        return (aIdx === -1 ? 999 : aIdx) - (bIdx === -1 ? 999 : bIdx);
    });

    let html = '';
    sortedTypes.forEach(type => {
        const artifacts = grouped[type];
        const iconInfo = getFileIconInfo(type);

        // Add a subtle category header if multiple types
        if (sortedTypes.length > 1) {
            html += `<p class="text-[9px] font-bold text-text-muted uppercase tracking-wider mt-2 mb-1 first:mt-0">${iconInfo.label || type.toUpperCase()}</p>`;
        }

        artifacts.forEach((artifact, idx) => {
            const globalIndex = state.artifacts.indexOf(artifact);
            html += `
                <div class="artifact-item flex items-center gap-3 p-2.5 rounded-lg bg-surface-dark/80 border border-border-subtle-inv hover:border-primary/30 transition-all group cursor-pointer" data-index="${globalIndex}" data-testid="artifact" data-name="${escapeHtml(artifact.name)}">
                    <div class="h-9 w-9 rounded-lg ${iconInfo.bg} ${iconInfo.text} flex items-center justify-center border ${iconInfo.border} flex-shrink-0">
                        <span class="material-symbols-outlined text-[18px]">${iconInfo.icon}</span>
                    </div>
                    <div class="flex-1 min-w-0">
                        <p class="text-xs font-medium text-text-theme truncate group-hover:text-primary transition-colors">${escapeHtml(artifact.name)}</p>
                        <p class="text-[10px] text-text-muted">${formatBytes(artifact.size)}${artifact.preview ? ' • Click to preview' : ''}</p>
                    </div>
                    <div class="flex gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity">
                        <button class="artifact-view p-1.5 text-text-muted hover:text-text-theme hover:bg-hover-bg-strong rounded transition-colors" title="Preview">
                            <span class="material-symbols-outlined text-[16px]">visibility</span>
                        </button>
                        <button class="artifact-download p-1.5 text-text-muted hover:text-primary hover:bg-primary/10 rounded transition-colors" title="Download">
                            <span class="material-symbols-outlined text-[16px]">download</span>
                        </button>
                    </div>
                </div>
            `;
        });
    });

    // Add summary at top
    const summary = `
        <div class="flex items-center justify-between mb-2 pb-2 border-b border-border-subtle-inv">
            <span class="text-[10px] text-text-subtle">${state.artifacts.length} file${state.artifacts.length !== 1 ? 's' : ''} generated</span>
            <button class="clear-artifacts text-[10px] text-text-muted hover:text-red-400 transition-colors">Clear</button>
        </div>
    `;

    elements.artifactsList.innerHTML = summary + html;

    // Add event listeners
    elements.artifactsList.querySelectorAll('.artifact-item').forEach((item) => {
        const index = parseInt(item.dataset.index);
        const artifact = state.artifacts[index];

        if (!artifact) return;

        item.querySelector('.artifact-download')?.addEventListener('click', (e) => {
            e.stopPropagation();
            downloadArtifact(artifact.path, artifact.name);
        });

        item.querySelector('.artifact-view')?.addEventListener('click', (e) => {
            e.stopPropagation();
            previewArtifact(artifact);
        });

        // Click on item to view
        item.addEventListener('click', () => {
            previewArtifact(artifact);
        });
    });

    // Clear artifacts button
    elements.artifactsList.querySelector('.clear-artifacts')?.addEventListener('click', async () => {
        if (state.currentSessionId) {
            try {
                const response = await fetch(
                    `${CONFIG.apiBaseUrl}/api/clear-artifacts?session_id=${encodeURIComponent(state.currentSessionId)}`,
                    { method: 'POST' },
                );
                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}`);
                }
            } catch (error) {
                console.error('Could not clear server artifacts:', error);
                showToast('Could not clear artifacts on server', 'error');
                return;
            }
        }
        state.artifacts = [];
        saveCurrentSession();
        renderArtifacts();
        showToast('Artifacts cleared', 'info');
    });
}

// The server finds an artifact inside the session's workspace. Asked without
// the session it looks in the directory above every session's, where no
// artifact is, so every preview and download from the panel answered 404.
// Accepts either a path string or an artifact object ({ path, name }).
function artifactUrl(pathOrArtifact) {
    const raw = typeof pathOrArtifact === 'string'
        ? pathOrArtifact
        : (pathOrArtifact?.path || pathOrArtifact?.name || '');
    if (/^https?:\/\//i.test(raw)) return raw;
    const params = new URLSearchParams({ path: raw });
    if (state.currentSessionId) params.set('session_id', state.currentSessionId);
    return `${CONFIG.apiBaseUrl}/api/download?${params.toString()}`;
}

// The server types artifacts coarsely ("data", "image", "text"); the preview
// needs to know a CSV from a JSON file, which only the name says.
function artifactKind(artifact) {
    const extension = (artifact.name || '').split('.').pop().toLowerCase();
    return extension === 'jpeg' ? 'jpg' : extension;
}

const IMAGE_KINDS = ['png', 'jpg', 'gif', 'svg'];
const TEXT_KINDS = ['csv', 'tsv', 'json', 'md', 'txt', 'py', 'js', 'sh', 'fasta', 'fa', 'faa', 'smi', 'smiles', 'sdf', 'pdbqt', 'log', 'yaml', 'yml'];

// What a text preview shows. A whole results table does not belong in a modal.
const PREVIEW_CHARS = 20000;

/*
 * Open an artifact.
 *
 * A structure used to reach the viewer only when its path began with
 * "http". Everything an agent produces is a workspace path, so no
 * structure the run itself built could ever be displayed: the branch fell
 * through to a toast claiming the structure was in the viewer when nothing
 * had been loaded at all. They are fetched from the run's own workspace
 * now, through the download endpoint that already serves this panel.
 */
function previewArtifact(artifact) {
    const kind = artifactKind(artifact);
    if (artifact.preview === undefined && TEXT_KINDS.includes(kind)) {
        // Nothing the server sends carries the file's content, so the
        // preview read `artifact.preview`, found nothing, and every modal
        // said "No preview available". It is fetched when it is wanted.
        fetch(artifactUrl(artifact))
            .then(response => {
                if (!response.ok) throw new Error(`HTTP ${response.status}`);
                return response.text();
            })
            .then(text => showArtifactPreviewModal({ ...artifact, preview: text.slice(0, PREVIEW_CHARS) }))
            .catch(error => showToast(`Could not preview ${artifact.name}: ${error.message}`, 'error'));
        return;
    }
    if (artifact.type === 'pdb') {
        loadStructureArtifact(artifact);
    } else {
        showArtifactPreviewModal(artifact);
    }
}

async function loadStructureArtifact(artifact) {
    const name = artifact.name || artifact.path || 'structure';
    try {
        showToast(`Loading ${name}…`, 'info');
        const response = await fetch(artifactUrl(artifact));
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
        const content = await response.text();
        if (!content.trim()) throw new Error('the file is empty');
        // mmCIF and PDB are different formats; NGL must be told which.
        const ext = name.toLowerCase().endsWith('.cif') ? 'cif' : 'pdb';
        loadStructure(content, ext, name);
    } catch (error) {
        console.error('structure load failed:', error);
        showToast(`Could not load ${name}: ${error.message}`, 'error');
        logTerminal(`Failed to load structure ${name}: ${error.message}`);
    }
}

function showArtifactPreviewModal(artifact) {
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm p-4';
    modal.dataset.testid = 'artifact-preview';

    // Determine icon and color based on type
    const typeConfig = {
        csv: { icon: 'table_chart', color: 'emerald', label: 'Table Data' },
        json: { icon: 'data_object', color: 'amber', label: 'JSON Data' },
        md: { icon: 'description', color: 'blue', label: 'Report' },
        py: { icon: 'code', color: 'yellow', label: 'Python Code' },
        js: { icon: 'code', color: 'yellow', label: 'JavaScript' },
        fasta: { icon: 'genetics', color: 'primary', label: 'Sequence' },
        fa: { icon: 'genetics', color: 'primary', label: 'Sequence' },
        faa: { icon: 'genetics', color: 'primary', label: 'Sequence' },
        smi: { icon: 'science', color: 'teal', label: 'SMILES' },
        smiles: { icon: 'science', color: 'teal', label: 'SMILES' },
        sdf: { icon: 'science', color: 'teal', label: 'Molecule' },
        pdbqt: { icon: 'view_in_ar', color: 'indigo', label: 'Docking Structure' },
        txt: { icon: 'article', color: 'slate', label: 'Text' },
        sh: { icon: 'terminal', color: 'green', label: 'Shell Script' },
    };

    const kind = artifactKind(artifact);
    const config = typeConfig[kind] || typeConfig.txt;

    // Format preview content based on type
    let previewHtml = '';
    const preview = artifact.preview || '';

    if (kind === 'csv') {
        // Render CSV as table
        const lines = preview.split('\n').filter(l => l.trim());
        if (lines.length > 0) {
            previewHtml = '<div class="overflow-x-auto"><table class="w-full text-xs border-collapse">';
            previewHtml += '<thead class="bg-surface-dark"><tr>';
            const headers = lines[0].split(',');
            headers.forEach(h => {
                previewHtml += `<th class="border border-border-inverse px-3 py-2 text-left text-text-theme font-medium">${escapeHtml(h)}</th>`;
            });
            previewHtml += '</tr></thead><tbody>';

            for (let i = 1; i < Math.min(lines.length, 15); i++) {
                previewHtml += '<tr class="hover:bg-hover-bg">';
                const cells = lines[i].split(',');
                cells.forEach(c => {
                    previewHtml += `<td class="border border-border-inverse px-3 py-2 text-text-subtle">${renderTextWithEntities(c)}</td>`;
                });
                previewHtml += '</tr>';
            }
            previewHtml += '</tbody></table></div>';
            if (lines.length > 15) {
                previewHtml += `<p class="text-xs text-text-muted mt-2">... and ${lines.length - 15} more rows</p>`;
            }
        }
    } else if (IMAGE_KINDS.includes(kind)) {
        // Render image
        const imgUrl = artifactUrl(artifact.path);
        previewHtml = `
            <div class="flex flex-col items-center justify-center p-4">
                <img src="${imgUrl}" class="max-w-full max-h-[60vh] rounded shadow-lg border border-border-inverse" alt="${escapeHtml(artifact.name)}" />
                <p class="text-[10px] text-text-muted mt-4 font-mono">${artifact.path}</p>
            </div>
        `;
    } else if (kind === 'json') {
        // Syntax highlight JSON
        const highlighted = preview
            .replace(/"([^"]+)":/g, '<span class="text-blue-400">"$1"</span>:')
            .replace(/: "([^"]+)"/g, ': <span class="text-amber-300">"$1"</span>')
            .replace(/: (\d+)/g, ': <span class="text-emerald-400">$1</span>')
            .replace(/: (true|false)/g, ': <span class="text-purple-400">$1</span>');
        previewHtml = `<pre class="text-xs font-mono whitespace-pre-wrap overflow-auto max-h-96">${highlighted}</pre>`;
    } else if (kind === 'md') {
        // Render markdown
        if (typeof marked !== 'undefined') {
            previewHtml = `<div class="prose prose-sm prose-invert max-w-none overflow-auto max-h-96">${linkifyEntities(marked.parse(preview))}</div>`;
        } else {
            previewHtml = `<pre class="text-xs whitespace-pre-wrap overflow-auto max-h-96">${escapeHtml(preview)}</pre>`;
        }
    } else if (preview) {
        // Code or text
        previewHtml = `<pre class="text-xs font-mono whitespace-pre-wrap overflow-auto max-h-96 text-text-theme">${escapeHtml(preview)}</pre>`;
    }

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-3xl max-h-[90vh] overflow-hidden animate-fadeIn flex flex-col">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv flex-shrink-0">
                <div class="flex items-center gap-3">
                    <div class="h-10 w-10 rounded-lg bg-${config.color}-500/20 flex items-center justify-center border border-${config.color}-500/30">
                        <span class="material-symbols-outlined text-${config.color}-400">${config.icon}</span>
                    </div>
                    <div>
                        <h3 class="text-base font-bold text-text-theme">${escapeHtml(artifact.name)}</h3>
                        <p class="text-xs text-text-subtle">${config.label} • ${formatBytes(artifact.size)}</p>
                    </div>
                </div>
                <div class="flex gap-2">
                    <button class="download-btn flex items-center gap-2 px-3 py-1.5 rounded-lg bg-primary/20 hover:bg-primary/30 border border-primary/30 text-xs font-medium text-primary transition-all">
                        <span class="material-symbols-outlined text-[16px]">download</span>
                        Download
                    </button>
                    <button class="modal-close p-2 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                        <span class="material-symbols-outlined">close</span>
                    </button>
                </div>
            </div>
            <div class="flex-1 overflow-auto p-4 bg-hover-bg">
                ${previewHtml || '<p class="text-text-muted text-sm">No preview available</p>'}
            </div>
        </div>
    `;

    document.body.appendChild(modal);

    // Event listeners
    modal.querySelector('.modal-close')?.addEventListener('click', () => modal.remove());
    modal.querySelector('.download-btn')?.addEventListener('click', () => {
        downloadArtifact(artifact.path, artifact.name);
    });
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });
}

function downloadArtifact(path, filename) {
    const link = document.createElement('a');
    link.href = artifactUrl(path);
    link.download = filename || 'download';
    link.click();
    showToast('Downloading: ' + filename, 'success');
}

function getFileIconInfo(type) {
    const icons = {
        'pdb': { icon: 'view_in_ar', bg: 'bg-indigo-500/20', text: 'text-indigo-400', border: 'border-indigo-500/30', label: '3D Structure' },
        'csv': { icon: 'table_chart', bg: 'bg-emerald-500/20', text: 'text-emerald-400', border: 'border-emerald-500/30', label: 'Table' },
        'png': { icon: 'image', bg: 'bg-pink-500/20', text: 'text-pink-400', border: 'border-pink-500/30', label: 'Image' },
        'jpg': { icon: 'image', bg: 'bg-pink-500/20', text: 'text-pink-400', border: 'border-pink-500/30', label: 'Image' },
        'jpeg': { icon: 'image', bg: 'bg-pink-500/20', text: 'text-pink-400', border: 'border-pink-500/30', label: 'Image' },
        'json': { icon: 'data_object', bg: 'bg-amber-500/20', text: 'text-amber-400', border: 'border-amber-500/30', label: 'Data' },
        'txt': { icon: 'article', bg: 'bg-slate-500/20', text: 'text-text-subtle', border: 'border-slate-500/30', label: 'Text' },
        'fasta': { icon: 'genetics', bg: 'bg-primary/20', text: 'text-primary', border: 'border-primary/30', label: 'Sequence' },
        'md': { icon: 'description', bg: 'bg-blue-500/20', text: 'text-blue-400', border: 'border-blue-500/30', label: 'Report' },
        'pdf': { icon: 'picture_as_pdf', bg: 'bg-rose-500/20', text: 'text-rose-400', border: 'border-rose-500/30', label: 'PDF Document' },
        'xlsx': { icon: 'table_view', bg: 'bg-emerald-500/20', text: 'text-emerald-400', border: 'border-emerald-500/30', label: 'Excel' },
        'xls': { icon: 'table_view', bg: 'bg-emerald-500/20', text: 'text-emerald-400', border: 'border-emerald-500/30', label: 'Excel' },
        'py': { icon: 'code', bg: 'bg-yellow-500/20', text: 'text-yellow-400', border: 'border-yellow-500/30', label: 'Python' },
        'js': { icon: 'javascript', bg: 'bg-yellow-500/20', text: 'text-yellow-400', border: 'border-yellow-500/30', label: 'JavaScript' },
        'sh': { icon: 'terminal', bg: 'bg-green-500/20', text: 'text-green-400', border: 'border-green-500/30', label: 'Script' },
        'html': { icon: 'html', bg: 'bg-orange-500/20', text: 'text-orange-400', border: 'border-orange-500/30', label: 'HTML' },
        'sql': { icon: 'database', bg: 'bg-cyan-500/20', text: 'text-cyan-400', border: 'border-cyan-500/30', label: 'SQL' },
    };
    return icons[type?.toLowerCase()] || icons.txt;
}

// =====================================================
// AUDIT LOG
// =====================================================


// =====================================================
// 3D MOLECULAR VIEWER
// =====================================================

function initViewerControls() {
    const viewerContainer = document.getElementById('viewerContainer');
    if (!viewerContainer) return;

    // Fullscreen button
    const fullscreenBtn = viewerContainer.querySelector('.viewer-fullscreen');
    if (fullscreenBtn) {
        fullscreenBtn.addEventListener('click', () => {
            if (document.fullscreenElement) {
                document.exitFullscreen();
            } else {
                viewerContainer.requestFullscreen().catch(err => {
                    showToast('Fullscreen not available', 'warning');
                });
            }
        });
    }

    // Spin toggle
    const spinBtn = viewerContainer.querySelector('.viewer-spin');
    let isSpinning = false;
    if (spinBtn) {
        spinBtn.addEventListener('click', () => {
            if (state.nglStage) {
                isSpinning = !isSpinning;
                state.nglStage.setSpin(isSpinning);
                spinBtn.classList.toggle('text-primary', isSpinning);
                spinBtn.classList.toggle('bg-primary/20', isSpinning);
            } else {
                showToast('No structure loaded', 'info');
            }
        });
    }

    // Reset view
    const resetBtn = viewerContainer.querySelector('.viewer-reset');
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            if (state.nglStage) {
                state.nglStage.autoView();
                showToast('View reset', 'info');
            }
        });
    }

    // Zoom in
    const zoomInBtn = viewerContainer.querySelector('.viewer-zoom-in');
    if (zoomInBtn) {
        zoomInBtn.addEventListener('click', () => {
            if (state.nglStage) {
                const zoom = state.nglStage.viewer.camera.zoom;
                state.nglStage.viewer.camera.zoom = zoom * 1.2;
                state.nglStage.viewer.requestRender();
            }
        });
    }

    // Zoom out
    const zoomOutBtn = viewerContainer.querySelector('.viewer-zoom-out');
    if (zoomOutBtn) {
        zoomOutBtn.addEventListener('click', () => {
            if (state.nglStage) {
                const zoom = state.nglStage.viewer.camera.zoom;
                state.nglStage.viewer.camera.zoom = zoom / 1.2;
                state.nglStage.viewer.requestRender();
            }
        });
    }

    // Drag and drop PDB files
    viewerContainer.addEventListener('dragover', (e) => {
        e.preventDefault();
        viewerContainer.classList.add('border-primary', 'border-2');
    });

    viewerContainer.addEventListener('dragleave', () => {
        viewerContainer.classList.remove('border-primary', 'border-2');
    });

    viewerContainer.addEventListener('drop', async (e) => {
        e.preventDefault();
        viewerContainer.classList.remove('border-primary', 'border-2');

        const file = e.dataTransfer.files[0];
        if (file && (file.name.endsWith('.pdb') || file.name.endsWith('.cif'))) {
            try {
                const content = await file.text();
                loadStructure(content);
                showToast(`Loaded: ${file.name}`, 'success');
            } catch (err) {
                showToast('Failed to load file', 'error');
            }
        } else {
            showToast('Please drop a PDB or CIF file', 'warning');
        }
    });
}

function loadStructure(pdbContent, ext = 'pdb', label = '') {
    if (!pdbContent) return;

    state.currentPdbContent = pdbContent;
    state.currentStructureName = label;

    if (typeof NGL === 'undefined') {
        showToast('NGL.js not loaded', 'error');
        return;
    }

    const viewer = elements.structureViewer;
    if (!viewer) return;

    // Clear and prepare viewer
    viewer.innerHTML = '';
    viewer.style.width = '100%';
    viewer.style.height = '100%';

    try {
        // Dispose existing stage
        if (state.nglStage) {
            state.nglStage.dispose();
        }

        // Create new stage
        state.nglStage = new NGL.Stage(viewer, {
            backgroundColor: state.settings.theme === 'dark' ? '#000000' : '#f0f5f6',
            quality: 'high',
        });

        // Load structure
        const blob = new Blob([pdbContent], { type: 'text/plain' });
        state.nglStage.loadFile(blob, { ext }).then((component) => {
            // Add representations
            component.addRepresentation('cartoon', {
                color: 'chainname',
                smoothSheet: true,
            });
            component.addRepresentation('ball+stick', {
                sele: 'ligand',
                colorScheme: 'element',
            });
            component.addRepresentation('surface', {
                sele: 'polymer',
                opacity: 0.1,
                color: 'electrostatic',
            });

            state.nglStage.autoView();
            state.nglStage.setSpin(true);

            // Stop spin after 3 seconds
            setTimeout(() => {
                if (state.nglStage) state.nglStage.setSpin(false);
            }, 3000);

            if (elements.viewerPlaceholder) elements.viewerPlaceholder.classList.add('hidden');
            showToast(label ? `Loaded ${label}` : 'Structure loaded', 'success');
        }).catch((error) => {
            // A structure that will not parse used to leave an empty black
            // box and a success toast that had already fired.
            console.error('NGL parse failed:', error);
            showToast(`Could not render ${label || 'structure'}`, 'error');
            logTerminal(`NGL could not parse ${label || 'the structure'}`);
        });

        // Handle resize
        const resizeObserver = new ResizeObserver(() => {
            if (state.nglStage) state.nglStage.handleResize();
        });
        resizeObserver.observe(viewer);

        logTerminal(`Rendering ${label || 'structure'}`);

    } catch (error) {
        console.error('NGL error:', error);
        showToast('Failed to render structure', 'error');
    }
}

// =====================================================
// SIDEBAR & NAVIGATION
// =====================================================

function initSidebarNavigation() {
    // Navigation links
    document.querySelectorAll('.nav-link').forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();

            // Update active state
            document.querySelectorAll('.nav-link').forEach(l => {
                l.classList.remove('bg-primary/20', 'border-primary/20', 'text-primary', 'border');
                l.classList.add('text-text-subtle');
            });
            link.classList.add('bg-primary/20', 'border', 'border-primary/20', 'text-primary');
            link.classList.remove('text-text-subtle');

            const text = link.textContent.trim();
            if (text.includes('History')) {
                showHistoryPanel();
            } else if (text.includes('Agent Library')) {
                showAgentLibrary();
            } else if (text.includes('Project Index')) {
                showProjectIndex();
            } else if (text.includes('Tool Registry')) {
                showToolRegistry();
            } else if (text.includes('Sandbox Terminal')) {
                showSandboxTerminal();
            }
        });
    });
}

function initMobileMenu() {
    const mobileBtn = document.getElementById('mobileMenuBtn');
    const sidebar = document.getElementById('sidebar');
    const overlay = document.getElementById('sidebarOverlay');

    if (mobileBtn && sidebar) {
        mobileBtn.addEventListener('click', () => {
            sidebar.classList.toggle('hidden');
            sidebar.classList.toggle('lg:flex');
            sidebar.classList.toggle('flex');
            sidebar.classList.toggle('fixed');
            sidebar.classList.toggle('z-50');
            sidebar.classList.toggle('left-0');
            sidebar.classList.toggle('top-0');
            overlay?.classList.toggle('hidden');
        });
    }

    // Close sidebar when clicking overlay
    overlay?.addEventListener('click', () => {
        sidebar?.classList.add('hidden');
        sidebar?.classList.remove('flex', 'fixed', 'z-50', 'left-0', 'top-0');
        sidebar?.classList.add('lg:flex');
        overlay?.classList.add('hidden');
    });
}

function renderRecentSessions() {
    if (!elements.recentSessions) return;

    const recentHtml = state.sessions.slice(0, 5).map(session => {
        const isActive = session.id === state.currentSessionId;
        return `
            <div class="session-item flex items-center gap-2 group ${isActive ? 'bg-hover-bg' : ''}" data-id="${session.id}">
                <button class="session-load flex-1 text-left px-3 py-2 text-sm ${isActive ? 'text-primary' : 'text-text-subtle'} hover:text-text-theme rounded-lg truncate transition-colors">
                    ${escapeHtml(session.title)}
                </button>
                <button class="session-delete hidden group-hover:block p-1 text-text-muted hover:text-red-400 rounded transition-colors" title="Delete">
                    <span class="material-symbols-outlined text-[16px]">close</span>
                </button>
            </div>
        `;
    }).join('');

    elements.recentSessions.innerHTML = recentHtml || '<p class="px-3 py-2 text-xs text-text-muted">No recent sessions</p>';

    // Add event listeners
    elements.recentSessions.querySelectorAll('.session-item').forEach(item => {
        const sessionId = item.dataset.id;

        item.querySelector('.session-load')?.addEventListener('click', () => {
            loadSession(sessionId);
        });

        item.querySelector('.session-delete')?.addEventListener('click', (e) => {
            e.stopPropagation();
            if (confirm('Delete this session?')) {
                deleteSession(sessionId);
            }
        });
    });
}

function showHistoryPanel() {
    // Create modal
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm';

    const sessionsHtml = state.sessions.length > 0
        ? state.sessions.map(s => `
            <div class="session-row flex items-center gap-3 p-3 hover:bg-hover-bg rounded-lg cursor-pointer transition-all group" data-id="${s.id}">
                <span class="material-symbols-outlined text-text-subtle text-[18px]">description</span>
                <div class="flex-1 min-w-0">
                    <p class="text-sm font-medium text-text-theme truncate">${escapeHtml(s.title)}</p>
                    <p class="text-[10px] text-text-subtle">${new Date(s.createdAt).toLocaleString()} • ${s.messages?.length || 0} messages</p>
                </div>
                <button class="session-delete opacity-0 group-hover:opacity-100 p-1 text-text-subtle hover:text-red-400 transition-all">
                    <span class="material-symbols-outlined text-[16px]">delete</span>
                </button>
            </div>
        `).join('')
        : '<p class="text-center py-8 text-text-subtle">No sessions in history</p>';

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-lg mx-4 overflow-hidden animate-fadeIn">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">history</span>
                    Session History
                </h3>
                <button class="modal-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="max-h-96 overflow-y-auto custom-scrollbar p-2">
                ${sessionsHtml}
            </div>
        </div>
    `;

    document.body.appendChild(modal);

    // Close button
    modal.querySelector('.modal-close')?.addEventListener('click', () => modal.remove());
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });

    // Session rows
    modal.querySelectorAll('.session-row').forEach(row => {
        row.addEventListener('click', (e) => {
            if (!e.target.closest('.session-delete')) {
                loadSession(row.dataset.id);
                modal.remove();
            }
        });

        row.querySelector('.session-delete')?.addEventListener('click', (e) => {
            e.stopPropagation();
            deleteSession(row.dataset.id);
            row.remove();
        });
    });
}

function showAgentLibrary() {
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm';

    const categories = {};
    Object.entries(AGENTS).forEach(([id, agent]) => {
        const cat = agent.category || 'Other';
        if (!categories[cat]) categories[cat] = [];
        categories[cat].push({ id, ...agent });
    });

    let agentsHtml = '';
    for (const [category, agents] of Object.entries(categories)) {
        agentsHtml += `<h4 class="text-xs font-bold text-text-subtle uppercase tracking-wider mt-3 mb-2">${category} (${agents.length})</h4>`;
        agentsHtml += agents.map(agent => {
            const colorClass = getColorClass(agent.color);
            return `
                <div class="flex items-center gap-3 p-3 rounded-lg border border-border-subtle-inv bg-surface-card/50 hover:border-primary/30 transition-all">
                    <div class="h-10 w-10 rounded-lg ${colorClass.bg} flex items-center justify-center border ${colorClass.border}">
                        <span class="material-symbols-outlined ${colorClass.text}">${agent.icon}</span>
                    </div>
                    <div class="flex-1">
                        <p class="text-sm font-bold text-text-theme">${agent.label}</p>
                        <p class="text-xs text-text-subtle">${agent.description}</p>
                    </div>
                    <span class="text-[10px] px-2 py-0.5 rounded-full bg-hover-bg text-text-subtle">${agent.id}</span>
                </div>
            `;
        }).join('');
    }

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-2xl mx-4 overflow-hidden animate-fadeIn">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">smart_toy</span>
                    Agent Library
                    <span class="text-xs font-normal text-text-subtle ml-2">${Object.keys(AGENTS).length} agents</span>
                </h3>
                <button class="modal-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="max-h-[70vh] overflow-y-auto custom-scrollbar p-4 grid gap-2">
                ${agentsHtml}
            </div>
        </div>
    `;

    document.body.appendChild(modal);
    modal.querySelector('.modal-close')?.addEventListener('click', () => modal.remove());
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });
}

function showProjectIndex() {
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm';

    const artifactsHtml = state.artifacts.length > 0
        ? state.artifacts.map(a => {
            const iconInfo = getFileIconInfo(a.type);
            return `
                <div class="flex items-center gap-3 p-3 rounded-lg border border-border-subtle-inv hover:border-primary/30 transition-all cursor-pointer" onclick="window.open('${artifactUrl(a.path)}')">
                    <div class="h-10 w-10 rounded-lg ${iconInfo.bg} flex items-center justify-center border ${iconInfo.border}">
                        <span class="material-symbols-outlined ${iconInfo.text}">${iconInfo.icon}</span>
                    </div>
                    <div class="flex-1">
                        <p class="text-sm font-medium text-text-theme">${escapeHtml(a.name)}</p>
                        <p class="text-xs text-text-subtle">${formatBytes(a.size)}</p>
                    </div>
                </div>
            `;
        }).join('')
        : '<p class="text-center py-8 text-text-subtle">No artifacts in this project</p>';

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-lg mx-4 overflow-hidden animate-fadeIn">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">folder_open</span>
                    Project Files
                </h3>
                <button class="modal-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="max-h-96 overflow-y-auto custom-scrollbar p-4 grid gap-2">
                ${artifactsHtml}
            </div>
        </div>
    `;

    document.body.appendChild(modal);
    modal.querySelector('.modal-close')?.addEventListener('click', () => modal.remove());
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });
}

async function showToolRegistry() {
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm';

    let toolsHtml = '<p class="text-center py-8 text-text-subtle">Loading tools...</p>';

    try {
        const res = await fetch(`${CONFIG.apiBaseUrl}/api/tools/registry`);
        const data = await res.json();
        if (data.tools && data.tools.length > 0) {
            toolsHtml = data.tools.map(t => `
                <div class="flex items-center gap-3 p-3 rounded-lg border border-border-subtle-inv bg-surface-card/50">
                    <div class="h-10 w-10 rounded-lg bg-indigo-500/10 flex items-center justify-center border border-indigo-500/20">
                        <span class="material-symbols-outlined text-indigo-400">extension</span>
                    </div>
                    <div class="flex-1">
                        <p class="text-sm font-bold text-text-theme">${escapeHtml(t.name || t)}</p>
                        <p class="text-xs text-text-subtle">${escapeHtml(t.description || 'Custom tool')}</p>
                    </div>
                </div>
            `).join('');
        } else {
            toolsHtml = '<p class="text-center py-8 text-text-subtle">No custom tools registered yet</p>';
        }
    } catch (e) {
        toolsHtml = '<p class="text-center py-8 text-text-subtle">Could not load tool registry</p>';
    }

    const builtInHtml = Object.entries(AGENTS)
        .filter(([, a]) => a.category !== 'Core')
        .map(([id, agent]) => {
            const colorClass = getColorClass(agent.color);
            return `
                <div class="flex items-center gap-3 p-2 rounded-lg border border-border-subtle-inv bg-surface-card/30">
                    <span class="material-symbols-outlined text-sm ${colorClass.text}">${agent.icon}</span>
                    <span class="text-xs text-text-theme font-medium">${agent.label}</span>
                    <span class="text-[10px] text-text-muted ml-auto">${agent.category}</span>
                </div>
            `;
        }).join('');

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-2xl mx-4 overflow-hidden animate-fadeIn">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">extension</span>
                    Tool Registry
                </h3>
                <button class="modal-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="max-h-[70vh] overflow-y-auto custom-scrollbar p-4">
                <h4 class="text-sm font-bold text-text-theme mb-3">Custom Tools</h4>
                <div class="grid gap-3 mb-6">${toolsHtml}</div>
                <h4 class="text-sm font-bold text-text-theme mb-3">Built-in Agent Tools</h4>
                <div class="grid grid-cols-2 gap-2">${builtInHtml}</div>
            </div>
        </div>
    `;

    document.body.appendChild(modal);
    modal.querySelector('.modal-close')?.addEventListener('click', () => modal.remove());
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });
}

async function showSandboxTerminal() {
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm';

    let statusHtml = '<p class="text-text-subtle">Loading sandbox status...</p>';
    try {
        const res = await fetch(`${CONFIG.apiBaseUrl}/api/sandbox/status`);
        const data = await res.json();
        statusHtml = `
            <div class="grid gap-2 text-sm">
                <div class="flex justify-between"><span class="text-text-subtle">Status:</span><span class="text-emerald-400 font-bold">${data.status}</span></div>
                <div class="flex justify-between"><span class="text-text-subtle">Workspace:</span><span class="text-text-theme font-mono text-xs">${escapeHtml(data.workspace_dir || 'N/A')}</span></div>
                <div class="flex justify-between"><span class="text-text-subtle">Commands Run:</span><span class="text-text-theme">${data.command_history_count || 0}</span></div>
            </div>
        `;
    } catch (e) {
        statusHtml = '<p class="text-text-subtle">Sandbox is not running</p>';
    }

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-2xl mx-4 overflow-hidden animate-fadeIn">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">terminal</span>
                    Sandbox Terminal
                </h3>
                <button class="modal-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="p-4">
                <div class="bg-surface-darker rounded-lg p-4 border border-border-subtle-inv mb-4">
                    ${statusHtml}
                </div>
                <div class="bg-black rounded-lg p-4 font-mono text-sm text-green-400 min-h-[200px] border border-border-inverse">
                    <div id="sandbox-output" class="space-y-1">
                        <p class="text-text-muted">$ # Sandbox terminal - commands run by agents will appear here</p>
                        <p class="text-text-muted">$ # Use the Shell agent to execute commands</p>
                    </div>
                </div>
            </div>
        </div>
    `;

    document.body.appendChild(modal);
    modal.querySelector('.modal-close')?.addEventListener('click', () => modal.remove());
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });
}

// =====================================================
// EXPORT SESSION
// =====================================================

function initExportSession() {
    const exportBtn = document.querySelector('.export-btn');
    if (exportBtn) {
        exportBtn.addEventListener('click', exportCurrentSession);
    }
}

function exportCurrentSession() {
    const session = {
        id: state.currentSessionId,
        exportedAt: new Date().toISOString(),
        messages: state.messages,
        artifacts: state.artifacts.map(a => ({ name: a.name, type: a.type, size: a.size })),
        codeSteps: state.codeSteps,
        codePanels: state.codePanels,
    };

    const blob = new Blob([JSON.stringify(session, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `bioagents_session_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);

    showToast('Session exported', 'success');
    logTerminal('Session exported to JSON');
}

// =====================================================
// NOTIFICATIONS
// =====================================================

function initNotifications() {
    const notifBtn = document.querySelector('.notifications-btn');
    if (notifBtn) {
        notifBtn.addEventListener('click', showNotifications);
    }

    // Help button
    const helpBtn = document.querySelector('.help-btn');
    if (helpBtn) {
        helpBtn.addEventListener('click', showHelp);
    }
}

function showHelp() {
    // A browser modal dialog blocked the page, could not be styled, and was the one
    // panel Escape did not close. Everything else here is a modal; so is this.
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm p-4';
    const section = (title, rows) => `
                <div>
                    <p class="text-sm font-medium text-text-theme mb-2">${title}</p>
                    <ul class="space-y-1.5 text-sm text-text-subtle">
                        ${rows.map(([lead, rest]) => `<li><span class="text-text-theme">${lead}</span> ${rest}</li>`).join('')}
                    </ul>
                </div>`;
    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-lg overflow-hidden animate-fadeIn max-h-[85vh] flex flex-col">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv flex-shrink-0">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">help</span>
                    How BioAgents works
                </h3>
                <button class="help-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="p-5 space-y-5 overflow-y-auto custom-scrollbar">
                <p class="text-sm text-text-subtle">
                    Ask a computational biology question. A planner breaks it into a graph of
                    nodes, specialist agents run the independent ones in parallel inside a
                    sandboxed container, a verifier checks what landed on disk, and a
                    synthesizer writes the answer. Everything an agent produces appears under
                    Artifacts; the code it ran appears under Code.
                </p>
                ${section('Getting started', [
                    ['Type a question', 'and press Run Agent.'],
                    ['Example chips', 'under the input fill in a question for you.'],
                    ['Attach a file', '(PDB, FASTA, CSV, JSON, …) to put it in the run\'s workspace.'],
                    ['Drop a PDB file', 'on the structure viewer to look at it without a run.'],
                ])}
                ${section('While a run is going', [
                    ['Type again', 'to steer the run; the agents see it on their next step.'],
                    ['Code', 'shows each agent\'s cells and their output as they execute.'],
                    ['Logs', 'shows the raw event stream, including retries and failures.'],
                ])}
                ${section('Keyboard', [
                    ['Enter', '— send.'],
                    ['Shift + Enter', '— newline.'],
                    ['Escape', '— close any panel.'],
                ])}
            </div>
        </div>
    `;
    document.body.appendChild(modal);
    modal.querySelector('.help-close')?.addEventListener('click', () => modal.remove());
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.remove(); });
}

function addNotification(message, type = 'info') {
    state.notifications.unshift({
        id: Date.now(),
        message,
        type,
        timestamp: new Date().toISOString(),
        read: false,
    });

    // Keep only last 20 notifications
    if (state.notifications.length > 20) {
        state.notifications = state.notifications.slice(0, 20);
    }

    renderNotificationBadge();
}

function renderNotificationBadge() {
    const unreadCount = state.notifications.filter(n => !n.read).length;
    const badge = document.querySelector('.notifications-badge') ||
                  document.querySelector('button:has(.material-symbols-outlined) span.bg-primary');

    if (badge) {
        badge.style.display = unreadCount > 0 ? 'block' : 'none';
    }
}

function showNotifications() {
    // Create modal
    const modal = document.createElement('div');
    modal.className = 'fixed inset-0 z-50 flex items-start justify-end p-4 pointer-events-none';
    modal.id = 'notificationsModal';

    const notifHtml = state.notifications.length > 0
        ? state.notifications.slice(0, 10).map(n => {
            const typeColors = {
                success: 'text-emerald-400 bg-emerald-500/10',
                error: 'text-red-400 bg-red-500/10',
                warning: 'text-amber-400 bg-amber-500/10',
                info: 'text-primary bg-primary/10',
            };
            const colors = typeColors[n.type] || typeColors.info;
            return `
                <div class="flex items-start gap-3 p-3 ${colors} rounded-lg">
                    <span class="material-symbols-outlined text-[16px] mt-0.5">${n.type === 'success' ? 'check_circle' : n.type === 'error' ? 'error' : 'info'}</span>
                    <div class="flex-1 min-w-0">
                        <p class="text-sm text-text-theme">${escapeHtml(n.message)}</p>
                        <p class="text-[10px] text-text-subtle mt-0.5">${new Date(n.timestamp).toLocaleTimeString()}</p>
                    </div>
                </div>
            `;
        }).join('')
        : '<p class="text-center py-8 text-text-subtle text-sm">No notifications</p>';

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-80 overflow-hidden pointer-events-auto animate-fadeIn mt-12">
            <div class="flex items-center justify-between p-3 border-b border-border-subtle-inv">
                <h3 class="text-sm font-bold text-text-theme">Notifications</h3>
                <div class="flex gap-1">
                    <button class="notif-clear text-[10px] text-text-subtle hover:text-text-theme px-2 py-1 hover:bg-hover-bg rounded transition-all">Clear all</button>
                    <button class="notif-close p-1 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded transition-all">
                        <span class="material-symbols-outlined text-[16px]">close</span>
                    </button>
                </div>
            </div>
            <div class="max-h-80 overflow-y-auto custom-scrollbar p-2 space-y-2">
                ${notifHtml}
            </div>
        </div>
    `;

    document.body.appendChild(modal);

    // Mark all as read
    state.notifications.forEach(n => n.read = true);
    renderNotificationBadge();

    // Close button
    modal.querySelector('.notif-close')?.addEventListener('click', () => modal.remove());

    // Clear all
    modal.querySelector('.notif-clear')?.addEventListener('click', () => {
        state.notifications = [];
        renderNotificationBadge();
        modal.remove();
        showToast('Notifications cleared', 'info');
    });

    // Click outside to close
    setTimeout(() => {
        document.addEventListener('click', function closeNotif(e) {
            if (!modal.contains(e.target)) {
                modal.remove();
                document.removeEventListener('click', closeNotif);
            }
        });
    }, 100);
}

// =====================================================
// SETTINGS
// =====================================================

// =====================================================
// THEME (light/dark mode)
// =====================================================

function setTheme(theme, { explicit = false } = {}) {
    state.settings.theme = theme;
    if (explicit) state.settings._themeExplicit = true;
    const html = document.documentElement;
    if (theme === 'dark') {
        html.classList.add('dark');
    } else {
        html.classList.remove('dark');
    }
    saveToStorage();
    updateNglBackground(theme);
}

function updateNglBackground(theme) {
    if (state.nglStage) {
        try {
            state.nglStage.setParameters({
                backgroundColor: theme === 'dark' ? '#000000' : '#f0f5f6',
            });
        } catch (e) {
            // NGL may not support setParameters in all versions
        }
    }
}

function initTheme() {
    const stored = state.settings && state.settings.theme;
    if (stored === 'light' || stored === 'dark') {
        setTheme(stored);
    } else {
        const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        setTheme(prefersDark ? 'dark' : 'light');
    }
}

function initThemeToggle() {
    const btn = document.getElementById('themeToggle');
    if (btn) {
        btn.addEventListener('click', () => {
            const next = state.settings.theme === 'dark' ? 'light' : 'dark';
            setTheme(next, { explicit: true });
            showToast(`Theme: ${next}`, 'success');
        });
    }

    // React to system preference if user hasn't explicitly chosen
    try {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
            // Only auto-switch if the user hasn't made an explicit choice in this session
            // (Setting persists, so once set it stays set.)
            if (!state.settings._themeExplicit) {
                setTheme(e.matches ? 'dark' : 'light');
            }
        });
    } catch (e) {
        // Older browsers may not support addEventListener on MediaQueryList
    }
}

function initSettings() {
    const settingsBtn = document.querySelector('.settings-btn');
    if (settingsBtn) {
        settingsBtn.addEventListener('click', showSettingsPanel);
    }

    // Terminal clear button
    const terminalClear = document.querySelector('.terminal-clear');
    if (terminalClear) {
        terminalClear.addEventListener('click', () => {
            if (elements.terminalContent) {
                elements.terminalContent.innerHTML = '';
                logTerminal('Log cleared');
            }
        });
    }
}

async function showSettingsPanel() {
    // The server routes by tier, not by a single model, and /api/llm/config
    // says so. The panel used to ask it for `provider` and `model`, fields no
    // version of this server has sent, so it logged an error every time it
    // opened and showed "Unavailable" for a configuration that was fine.
    let tiers = null;
    try {
        const response = await fetch(`${CONFIG.apiBaseUrl}/api/llm/config`, {cache: 'no-store'});
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        if (!payload.tiers || typeof payload.tiers !== 'object') {
            throw new Error('server sent no model tiers');
        }
        tiers = payload.tiers;
    } catch (error) {
        console.error('Could not load server model configuration:', error);
    }
    const tierRows = tiers
        ? Object.entries(tiers).map(([tier, model]) => `
                    <div class="flex items-baseline justify-between gap-4">
                        <span class="text-xs uppercase tracking-wide text-text-muted">${escapeHtml(tier)}</span>
                        <span class="text-sm text-text-theme break-all text-right">${escapeHtml(String(model))}</span>
                    </div>`).join('')
        : '<p class="text-sm text-text-subtle">Unavailable</p>';

    // Create modal
    const modal = document.createElement('div');
    modal.className = 'modal-overlay fixed inset-0 z-50 flex items-center justify-center bg-overlay backdrop-blur-sm';
    modal.id = 'settingsModal';

    modal.innerHTML = `
        <div class="bg-surface-dark border border-border-inverse rounded-xl shadow-2xl w-full max-w-lg mx-4 overflow-hidden animate-fadeIn max-h-[90vh] flex flex-col">
            <div class="flex items-center justify-between p-4 border-b border-border-subtle-inv flex-shrink-0">
                <h3 class="text-lg font-bold text-text-theme flex items-center gap-2">
                    <span class="material-symbols-outlined text-primary">settings</span>
                    Settings
                </h3>
                <button class="settings-close p-1.5 text-text-subtle hover:text-text-theme hover:bg-hover-bg-strong rounded-lg transition-all">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
            <div class="p-4 space-y-4 overflow-y-auto custom-scrollbar flex-1">
                <div class="flex items-center justify-between py-2">
                    <div>
                        <p class="text-sm font-medium text-text-theme">Theme</p>
                        <p class="text-xs text-text-subtle">Switch between light and dark mode</p>
                    </div>
                    <button class="setting-toggle w-12 h-6 rounded-full ${state.settings.theme === 'dark' ? 'bg-primary' : 'bg-hover-bg-strong'} relative transition-colors" data-setting="theme">
                        <span class="absolute top-1 ${state.settings.theme === 'dark' ? 'right-1' : 'left-1'} w-4 h-4 bg-white rounded-full transition-all"></span>
                    </button>
                </div>
                <div class="flex items-center justify-between py-2">
                    <div>
                        <p class="text-sm font-medium text-text-theme">Auto-scroll</p>
                        <p class="text-xs text-text-subtle">Scroll to new messages automatically</p>
                    </div>
                    <button class="setting-toggle w-12 h-6 rounded-full ${state.settings.autoScroll ? 'bg-primary' : 'bg-hover-bg-strong'} relative transition-colors" data-setting="autoScroll">
                        <span class="absolute top-1 ${state.settings.autoScroll ? 'right-1' : 'left-1'} w-4 h-4 bg-white rounded-full transition-all"></span>
                    </button>
                </div>
                <div class="flex items-center justify-between py-2">
                    <div>
                        <p class="text-sm font-medium text-text-theme">Notifications</p>
                        <p class="text-xs text-text-subtle">Show toast notifications</p>
                    </div>
                    <button class="setting-toggle w-12 h-6 rounded-full ${state.settings.notifications ? 'bg-primary' : 'bg-hover-bg-strong'} relative transition-colors" data-setting="notifications">
                        <span class="absolute top-1 ${state.settings.notifications ? 'right-1' : 'left-1'} w-4 h-4 bg-white rounded-full transition-all"></span>
                    </button>
                </div>

                <!-- Server LLM Configuration -->
                <div class="pt-4 border-t border-border-subtle-inv space-y-3">
                    <p class="text-sm font-medium text-text-theme flex items-center gap-2">
                        <span class="material-symbols-outlined text-primary text-[18px]">tune</span>
                        LLM Configuration
                    </p>
                    <p class="text-xs text-text-subtle">A node is routed by what it does. Set these in .env; the browser never holds a key.</p>
                    <div id="llmTiers" class="space-y-1.5">${tierRows}
                    </div>
                </div>

                <div class="pt-4 border-t border-border-subtle-inv">
                    <button class="clear-all-data w-full py-2.5 px-4 text-sm font-medium text-red-400 hover:text-red-300 hover:bg-red-500/10 border border-red-500/30 rounded-lg transition-all">
                        Clear All Data
                    </button>
                </div>
            </div>
        </div>
    `;

    document.body.appendChild(modal);

    // Close button
    modal.querySelector('.settings-close')?.addEventListener('click', () => modal.remove());

    // Click outside to close
    modal.addEventListener('click', (e) => {
        if (e.target === modal) modal.remove();
    });

    // Toggle buttons
    modal.querySelectorAll('.setting-toggle').forEach(btn => {
        btn.addEventListener('click', () => {
            const setting = btn.dataset.setting;

            if (setting === 'theme') {
                // Theme is light/dark, not boolean
                const next = state.settings.theme === 'dark' ? 'light' : 'dark';
                setTheme(next, { explicit: true });
                const isDark = next === 'dark';
                btn.classList.toggle('bg-primary', isDark);
                btn.classList.toggle('bg-hover-bg-strong', !isDark);
                btn.querySelector('span').classList.toggle('right-1', isDark);
                btn.querySelector('span').classList.toggle('left-1', !isDark);
                showToast(`Theme: ${next}`, 'success');
                return;
            }

            state.settings[setting] = !state.settings[setting];
            saveToStorage();

            // Update toggle visual
            btn.classList.toggle('bg-primary', state.settings[setting]);
            btn.classList.toggle('bg-hover-bg-strong', !state.settings[setting]);
            btn.querySelector('span').classList.toggle('right-1', state.settings[setting]);
            btn.querySelector('span').classList.toggle('left-1', !state.settings[setting]);

            showToast(`${setting} ${state.settings[setting] ? 'enabled' : 'disabled'}`, 'success');
        });
    });

    // Clear all data
    modal.querySelector('.clear-all-data')?.addEventListener('click', () => {
        if (confirm('Clear all sessions and data? This cannot be undone.')) {
            localStorage.removeItem(CONFIG.storageKey);
            state.sessions = [];
            state.messages = [];
            state.artifacts = [];
                    startNewSession();
            modal.remove();
            showToast('All data cleared', 'success');
        }
    });
}

// =====================================================
// ADVANCED MODE
// =====================================================

function initAdvancedModeToggle() {
    const btn = document.getElementById('advancedModeBtn');
    const label = document.getElementById('advancedModeLabel');
    if (!btn) return;

    updateAdvancedToggleVisual(btn, label, state.settings.advancedMode);

    btn.addEventListener('click', () => {
        state.settings.advancedMode = !state.settings.advancedMode;
        updateAdvancedToggleVisual(btn, label, state.settings.advancedMode);
        saveToStorage();
        renderAllMessages();
        showToast(
            state.settings.advancedMode
                ? 'Advanced mode enabled — showing all agent activity'
                : 'Advanced mode disabled — showing summary only',
            'info'
        );
    });
}

function updateAdvancedToggleVisual(btn, label, isOn) {
    const knob = btn.querySelector('span');
    if (isOn) {
        btn.style.background = 'rgba(7, 182, 213, 0.4)';
        btn.style.borderColor = 'rgba(7, 182, 213, 0.5)';
        knob.style.transform = 'translateX(18px)';
        knob.style.background = '#07b6d5';
        knob.style.boxShadow = '0 0 8px rgba(7, 182, 213, 0.5)';
        if (label) {
            label.style.color = '#07b6d5';
        }
    } else {
        btn.style.background = 'var(--tw-bg-surface-low)';
        btn.style.borderColor = 'var(--tw-border)';
        knob.style.transform = 'translateX(0)';
        knob.style.background = 'var(--tw-text-muted)';
        knob.style.boxShadow = 'none';
        if (label) {
            label.style.color = 'var(--tw-text-muted)';
        }
    }
}

// =====================================================
// TABS
// =====================================================

function initTabSwitcher() {
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset.tab;

            // Update button states
            document.querySelectorAll('.tab-btn').forEach(b => {
                b.classList.remove('text-text-theme', 'border-primary', 'bg-hover-bg');
                b.classList.add('text-text-muted', 'border-transparent');
            });
            btn.classList.add('text-text-theme', 'border-primary', 'bg-hover-bg');
            btn.classList.remove('text-text-muted', 'border-transparent');

            // Show/hide content
            document.querySelectorAll('.tab-content').forEach(c => c.classList.add('hidden'));
            document.getElementById(tab + 'Tab')?.classList.remove('hidden');
        });
    });
}

function initExampleChips() {
    document.querySelectorAll('.example-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const query = chip.dataset.query;
            if (query && elements.queryInput) {
                elements.queryInput.value = query;
                autoResizeTextarea();
                elements.queryInput.focus();
            }
        });
    });
}

// =====================================================
// UI HELPERS
// =====================================================

function setProcessingState(isProcessing) {
    state.isProcessing = isProcessing;

    if (elements.submitBtn) {
        elements.submitBtn.disabled = false; // Always enabled — acts as "Steer" during processing
        elements.submitBtn.innerHTML = isProcessing
            ? '<span class="material-symbols-outlined text-[18px]">navigation</span><span>Steer</span>'
            : '<span>Run Agent</span><span class="material-symbols-outlined text-[18px]">send</span>';
    }

    if (elements.queryInput) {
        elements.queryInput.disabled = false; // Keep input active for steering
        elements.queryInput.placeholder = isProcessing
            ? 'Steer agents \u2014 add context, redirect, or clarify...'
            : 'Describe a protein, paste a FASTA sequence, or ask a research question...';
    }

    updateStatus(isProcessing ? 'processing' : 'ready');
}

function updateStatus(status) {
    if (!elements.statusDot || !elements.statusText) return;

    elements.statusDot.className = 'w-2 h-2 rounded-full';

    switch (status) {
        case 'ready':
            elements.statusDot.classList.add('bg-green-500', 'animate-pulse');
            elements.statusText.textContent = 'System Ready • Awaiting Input';
            break;
        case 'processing':
            elements.statusDot.classList.add('bg-primary', 'animate-pulse');
            const agentName = state.currentAgent ? AGENTS[state.currentAgent]?.label : 'Agent';
            elements.statusText.textContent = `Processing • ${agentName} Active`;
            break;
        case 'disconnected':
            elements.statusDot.classList.add('bg-yellow-500');
            elements.statusText.textContent = 'Reconnecting...';
            break;
        case 'error':
            elements.statusDot.classList.add('bg-red-500');
            elements.statusText.textContent = 'Connection Error';
            break;
        case 'rest':
            elements.statusDot.classList.add('bg-blue-500', 'animate-pulse');
            elements.statusText.textContent = 'REST Mode • Ready';
            break;
    }
}

/*
 * The model's own reasoning, as opposed to the run's log.
 *
 * The panel carried only the log — plan summaries, retries, skips — and so
 * never showed any reasoning, because the runtime emitted the model's prose
 * only when a reply had no code block in it. Both now arrive, interleaved
 * in the order they happened, which is the useful order: a retry means
 * more once you can read what the model was thinking just before it.
 * They are told apart by shape, the log being one dim monospace line and
 * reasoning a block of prose attributed to an agent.
 */
function addReasoning(frame) {
    const panel = elements.reasoningTrace;
    if (!panel) return;

    if (panel.dataset.live !== 'true') {
        panel.innerHTML = '';
        panel.dataset.live = 'true';
    }

    const agent = AGENTS[frame.agent] || UNKNOWN_AGENT;
    const colorClass = getColorClass(agent.color);
    const time = new Date().toLocaleTimeString('en-US', { hour12: false });

    const block = document.createElement('div');
    block.className = 'reasoning-entry mb-3 pb-3 border-b border-border-subtle-inv/40 last:border-0';
    block.innerHTML = `
        <div class="flex items-center gap-2 mb-1">
            <span class="text-[9px] font-bold ${colorClass.bg} ${colorClass.text} px-1.5 py-0.5 rounded border ${colorClass.border}">${escapeHtml(agent.label.toUpperCase())}</span>
            ${frame.step ? `<span class="text-[9px] text-text-muted">step ${escapeHtml(frame.step)}</span>` : ''}
            <span class="text-[9px] text-text-muted font-mono ml-auto">${time}</span>
        </div>
        <p class="whitespace-pre-wrap text-[11px] leading-relaxed text-text-theme font-sans">${escapeHtml(frame.text)}</p>
    `;
    panel.appendChild(block);

    while (panel.children.length > REASONING_TRACE_LINES) {
        panel.firstChild.remove();
    }
    panel.scrollTop = panel.scrollHeight;
}

// The run log: what the orchestrator did. Goes to the strip at the foot of
// the window, and to the terminal panel.
function appendReasoning(message) {
    if (!elements.reasoningTrace) return;

    if (elements.reasoningTrace.dataset.live !== 'true') {
        elements.reasoningTrace.innerHTML = '';
        elements.reasoningTrace.dataset.live = 'true';
    }

    const time = new Date().toLocaleTimeString('en-US', { hour12: false });
    const line = document.createElement('p');
    line.className = 'whitespace-pre-wrap';
    line.innerHTML = `<span class="text-text-muted">[${time}]</span> ${escapeHtml(message)}`;
    elements.reasoningTrace.appendChild(line);

    while (elements.reasoningTrace.children.length > REASONING_TRACE_LINES) {
        elements.reasoningTrace.firstChild.remove();
    }
    elements.reasoningTrace.scrollTop = elements.reasoningTrace.scrollHeight;
}

function logTerminal(message) {
    appendReasoning(message);
    if (!elements.terminalContent) return;

    const time = new Date().toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const line = document.createElement('p');
    line.innerHTML = `<span class="text-text-muted">&gt;</span> <span class="text-text-muted">[${time}]</span> ${escapeHtml(message)}`;
    elements.terminalContent.appendChild(line);

    // Keep only last 15 lines
    while (elements.terminalContent.children.length > 15) {
        elements.terminalContent.firstChild.remove();
    }

    // Scroll terminal
    elements.terminalContent.parentElement?.scrollTo(0, elements.terminalContent.parentElement.scrollHeight);
}

function showToast(message, type = 'info') {
    if (!elements.toastContainer) return;

    const colors = {
        success: 'bg-emerald-500/20 border-emerald-500/50 text-emerald-400',
        error: 'bg-red-500/20 border-red-500/50 text-red-400',
        warning: 'bg-amber-500/20 border-amber-500/50 text-amber-400',
        info: 'bg-primary/20 border-primary/50 text-primary',
    };

    const icons = { success: 'check_circle', error: 'error', warning: 'warning', info: 'info' };

    const toast = document.createElement('div');
    toast.className = `flex items-center gap-3 px-4 py-3 rounded-lg border ${colors[type]} text-sm font-medium shadow-lg backdrop-blur-sm`;
    toast.style.animation = 'slideIn 0.3s ease-out';
    toast.dataset.testid = 'toast';
    toast.dataset.kind = type;
    toast.innerHTML = `
        <span class="material-symbols-outlined text-[18px]">${icons[type]}</span>
        <span class="flex-1">${escapeHtml(message)}</span>
        <button class="toast-close p-1 hover:bg-hover-bg-strong rounded transition-colors">
            <span class="material-symbols-outlined text-[14px]">close</span>
        </button>
    `;

    toast.querySelector('.toast-close')?.addEventListener('click', () => {
        toast.remove();
    });

    elements.toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(100%)';
        toast.style.transition = 'all 0.3s ease-out';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// =====================================================
// UTILITIES
// =====================================================

function getColorClass(color) {
    const colors = {
        primary: { bg: 'bg-primary/10', text: 'text-primary', border: 'border-primary/30' },
        slate: { bg: 'bg-hover-bg-strong', text: 'text-text-subtle', border: 'border-border-theme' },
        blue: { bg: 'bg-blue-500/10', text: 'text-blue-400', border: 'border-blue-500/30' },
        emerald: { bg: 'bg-emerald-500/10', text: 'text-emerald-400', border: 'border-emerald-500/30' },
        amber: { bg: 'bg-amber-500/10', text: 'text-amber-400', border: 'border-amber-500/30' },
        pink: { bg: 'bg-pink-500/10', text: 'text-pink-400', border: 'border-pink-500/30' },
        indigo: { bg: 'bg-indigo-500/10', text: 'text-indigo-400', border: 'border-indigo-500/30' },
        rose: { bg: 'bg-rose-500/10', text: 'text-rose-400', border: 'border-rose-500/30' },
        purple: { bg: 'bg-purple-500/10', text: 'text-purple-400', border: 'border-purple-500/30' },
        cyan: { bg: 'bg-cyan-500/10', text: 'text-cyan-400', border: 'border-cyan-500/30' },
        teal: { bg: 'bg-teal-500/10', text: 'text-teal-400', border: 'border-teal-500/30' },
        sky: { bg: 'bg-sky-500/10', text: 'text-sky-400', border: 'border-sky-500/30' },
        green: { bg: 'bg-green-500/10', text: 'text-green-400', border: 'border-green-500/30' },
        lime: { bg: 'bg-lime-500/10', text: 'text-lime-400', border: 'border-lime-500/30' },
        yellow: { bg: 'bg-yellow-500/10', text: 'text-yellow-400', border: 'border-yellow-500/30' },
        orange: { bg: 'bg-orange-500/10', text: 'text-orange-400', border: 'border-orange-500/30' },
        red: { bg: 'bg-red-500/10', text: 'text-red-400', border: 'border-red-500/30' },
        violet: { bg: 'bg-violet-500/10', text: 'text-violet-400', border: 'border-violet-500/30' },
        fuchsia: { bg: 'bg-fuchsia-500/10', text: 'text-fuchsia-400', border: 'border-fuchsia-500/30' },
    };
    return colors[color] || colors.slate;
}

function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = String(text);
    return div.innerHTML;
}

function formatTime(date) {
    if (!(date instanceof Date)) date = new Date(date);
    return date.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
}

function formatBytes(bytes) {
    if (!bytes) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

// =====================================================
// CSS ANIMATIONS
// =====================================================

const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { opacity: 0; transform: translateX(100%); }
        to { opacity: 1; transform: translateX(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-fadeIn {
        animation: fadeIn 0.3s ease-out;
    }
`;
document.head.appendChild(style);

// =====================================================
// DEMO FUNCTIONS
// =====================================================

async function loadDemoStructure(identifier) {
    /**
     * Load a protein structure from the demo API for 3D viewing.
     * @param {string} identifier - UniProt ID (e.g., "P04637") or PDB ID (e.g., "1YCR")
     */
    showToast(`Loading structure: ${identifier}...`, 'info');
    logTerminal(`Fetching structure: ${identifier}`);

    try {
        const response = await fetch(`${CONFIG.apiBaseUrl}/api/demo/structure/${identifier}`);
        if (!response.ok) {
            throw new Error(`Structure not found: ${identifier}`);
        }

        const data = await response.json();
        loadStructure(data.pdbContent);

        // Add as artifact only if not already present
        const artifactName = data.source === 'AlphaFold'
            ? `AF-${identifier}-F1-model_v4.pdb`
            : `${identifier}.pdb`;

        if (!state.artifacts.some(a => a.name.includes(identifier))) {
            addArtifact({
                name: artifactName,
                type: 'pdb',
                size: data.pdbContent.length,
                path: `demo://${artifactName}`,
            });
        }

        showToast(`Loaded ${data.source} structure: ${identifier}`, 'success');
        logTerminal(`Loaded structure from ${data.source}`);

        return data;
    } catch (error) {
        showToast(error.message, 'error');
        logTerminal(`ERROR: ${error.message}`);
        throw error;
    }
}

async function loadDemoArtifacts() {
    /**
     * Load available demo artifacts from the server.
     */
    try {
        const response = await fetch(`${CONFIG.apiBaseUrl}/api/demo/artifacts`);
        if (!response.ok) return;

        const data = await response.json();

        for (const artifact of data.artifacts) {
            addArtifact(artifact);
        }

        if (data.artifacts.length > 0) {
            showToast(`Found ${data.artifacts.length} artifacts`, 'success');
        }
    } catch (error) {
        console.log('No demo artifacts available');
    }
}

async function runDemo() {
    /**
     * Run a quick demo showcasing the UI features.
     */
    showToast('Starting demo...', 'info');
    logTerminal('=== DEMO MODE ACTIVATED ===');

    // Simulate agent workflow
    const agents = ['supervisor', 'research', 'analysis', 'protein_design', 'report'];

    for (let i = 0; i < agents.length; i++) {
        setActiveAgent(agents[i], (i + 1) * 20);
        await sleep(800);
    }

    // Load a demo structure (p53)
    try {
        await loadDemoStructure('P04637');
    } catch (e) {
        // Try a PDB structure instead
        try {
            await loadDemoStructure('1YCR');
        } catch (e2) {
            logTerminal('Could not load demo structure');
        }
    }

    // Add a demo message
    addAssistantMessage(`## Demo Complete! 🧬

This is a demonstration of the BioAgents UI capabilities:

### Features Showcased:
1. **Agent Workflow** - Multi-agent orchestration visualization
2. **3D Molecular Viewer** - Interactive protein structure display
3. **Artifacts Panel** - Generated files and outputs
4. **Chat Interface** - Natural language interaction

### Try These Queries:
- "Analyze the properties of human p53 protein (P04637)"
- "Fetch the structure of insulin (P01308)"
- "Search literature on CRISPR-Cas9 applications"

The system uses specialized AI agents for research, analysis, code generation, and protein design.`, 'research');

    setActiveAgent(null);
    logTerminal('Demo complete');
    showToast('Demo complete!', 'success');
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// =====================================================
// KNOWLEDGE-GRAPH ENTITY CARDS
// =====================================================

// A chip is a link out; a plain click opens a card with what CROssBAR and
// the source database say about the entity instead. Modifier clicks still
// open the source database directly, as a link should.
const kgCardCache = new Map();
const KG_CARD_WIDTH = 360;
const KG_CARD_GAP = 6;
const KG_CARD_MARGIN = 16;

// The chip the open card belongs to, so a scroll can move the card with it.
let kgCardChip = null;

function closeEntityCard() {
    kgCardChip = null;
    document.querySelectorAll('.kg-card').forEach(card => card.remove());
}

function placeEntityCard(card, chip) {
    const rect = chip.getBoundingClientRect();
    const width = Math.min(KG_CARD_WIDTH, window.innerWidth - 2 * KG_CARD_MARGIN);
    const left = Math.max(KG_CARD_MARGIN, Math.min(rect.left, window.innerWidth - width - KG_CARD_MARGIN));
    card.style.width = `${width}px`;
    card.style.left = `${left}px`;
    card.style.top = `${rect.bottom + KG_CARD_GAP}px`;
}

async function fetchEntityCard(curie) {
    if (kgCardCache.has(curie)) return kgCardCache.get(curie);
    const response = await fetch(`${CONFIG.apiBaseUrl}/api/kg/entity?id=${encodeURIComponent(curie)}`);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || response.statusText || 'request failed');
    kgCardCache.set(curie, data);
    return data;
}

async function openEntityCard(chip) {
    const curie = chip.dataset.curie || '';
    closeEntityCard();
    const card = document.createElement('div');
    card.className = 'kg-card';
    card.setAttribute('role', 'dialog');
    card.setAttribute('aria-label', curie);
    card.innerHTML = renderEntityCardMessage(curie, 'Loading…');
    document.body.appendChild(card);
    kgCardChip = chip;
    placeEntityCard(card, chip);
    try {
        const data = await fetchEntityCard(curie);
        if (card.isConnected) card.innerHTML = renderEntityCard(data);
    } catch (err) {
        if (card.isConnected) card.innerHTML = renderEntityCardMessage(curie, `Details unavailable: ${err.message}`);
    }
}

document.addEventListener('click', (e) => {
    const target = e.target;
    const chip = target && target.closest ? target.closest('.kg-chip') : null;
    if (chip) {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        openEntityCard(chip);
        return;
    }
    const description = target && target.closest ? target.closest('.kg-card-desc') : null;
    if (description) description.classList.toggle('kg-card-desc-open');
    if (!(target && target.closest && target.closest('.kg-card'))) closeEntityCard();
});

// The card is placed against the viewport, so when the page under it moves
// (a run streaming messages scrolls the chat) it follows its chip, and only
// goes once the chip itself is out of sight.
document.addEventListener('scroll', (e) => {
    const target = e.target;
    if (target && target.closest && target.closest('.kg-card')) return;
    const card = document.querySelector('.kg-card');
    if (!card || !kgCardChip) return;
    // What is drawn at the chip's centre: the chip, unless it scrolled out of
    // its panel or under the panel's header.
    const rect = kgCardChip.getBoundingClientRect();
    const atCentre = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
    const visible = kgCardChip.isConnected && Boolean(atCentre) && kgCardChip.contains(atCentre);
    if (visible) placeEntityCard(card, kgCardChip);
    else closeEntityCard();
}, true);

// =====================================================
// KEYBOARD SHORTCUTS
// =====================================================

document.addEventListener('keydown', (e) => {
    // Ctrl/Cmd + D for demo
    if ((e.ctrlKey || e.metaKey) && e.key === 'd') {
        e.preventDefault();
        runDemo();
    }

    // Escape closes any modal, not only the two that happened to be named.
    // The history, agent-library, tool-registry and sandbox panels are all
    // built as anonymous overlays, so Escape did nothing for them and the
    // only way out was finding the close button.
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal-overlay, .kg-card, #settingsModal, #notificationsModal')
            .forEach(m => m.remove());
    }
});

// =====================================================
// EXPOSE FOR DEBUGGING
// =====================================================

window.BioAgents = {
    state,
    loadStructure,
    loadDemoStructure,
    loadDemoArtifacts,
    runDemo,
    addArtifact,
    addAssistantMessage,
    setActiveAgent,
    showToast,
    logTerminal,
    renderAllMessages,
};
