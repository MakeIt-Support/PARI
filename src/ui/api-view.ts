/**
 * API console — create and revoke PARI API keys, and see the base URL that this
 * deployment actually serves.
 *
 * The base URL is derived from `window.location.origin`, so the instructions are
 * correct whether the site is on a Netlify preview, the production domain or a
 * custom domain. Keys are created by the `/api/keys` function and stored there
 * as salted SHA-256 hashes; the browser only keeps the plaintext key it was
 * shown so it can make calls and revoke it again.
 */

import type { ModelCard } from '../engine/model';
import { el, escapeHtml } from './dom';

export interface ApiViewProps {
  card: ModelCard | null;
}

interface StoredKey {
  id: string;
  label: string;
  prefix: string;
  key: string;
  created_at: string;
  revoked_at: string | null;
}

const STORAGE_KEY = 'pari-api-keys';

function baseUrl(): string {
  return `${window.location.origin}/api`;
}

function loadKeys(): StoredKey[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? (JSON.parse(raw) as StoredKey[]) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveKeys(keys: StoredKey[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(keys));
  } catch {
    // Storage may be unavailable; the keys still work for this page view.
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<{ status: number; body: T }> {
  const res = await fetch(`${baseUrl()}${path}`, init);
  const text = await res.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = { raw: text };
  }
  return { status: res.status, body: body as T };
}

function snippet(base: string, key: string): { label: string; language: string; code: string }[] {
  const messages = JSON.stringify([{ role: 'user', content: 'What is a river?' }]);
  return [
    {
      label: 'curl',
      language: 'bash',
      code: `curl -s ${base}/chat/completions \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"messages":[{"role":"user","content":"What is a river?"}],"max_tokens":100}'`,
    },
    {
      label: 'JavaScript',
      language: 'javascript',
      code: `const res = await fetch("${base}/chat/completions", {
  method: "POST",
  headers: {
    Authorization: \`Bearer ${key}\`,
    "Content-Type": "application/json",
  },
  body: JSON.stringify({ messages: [{ role: "user", content: "What is a river?" }] }),
});
const data = await res.json();
console.log(data.choices[0].message.content);`,
    },
    {
      label: 'Python',
      language: 'python',
      code: `import requests

res = requests.post(
    "${base}/chat/completions",
    headers={"Authorization": "Bearer ${key}"},
    json={"messages": [{"role": "user", "content": "What is a river?"}], "max_tokens": 100},
    timeout=120,
)
res.raise_for_status()
print(res.json()["choices"][0]["message"]["content"])`,
    },
    {
      label: 'OpenAI-compatible client',
      language: 'python',
      code: `from openai import OpenAI

# PARI answers in the same shape, so the official client works:
# "messages" in, "choices[0].message.content" out.
client = OpenAI(base_url="${base}", api_key="${key}")
reply = client.chat.completions.create(
    model="pari",
    messages=[{"role": "user", "content": "What is a river?"}],
)
print(reply.choices[0].message.content)`,
    },
    {
      label: 'messages payload',
      language: 'json',
      code: messages,
    },
  ];
}

export function renderApiView(props: ApiViewProps): HTMLElement {
  const page = el('div', { class: 'page' });
  const base = baseUrl();

  page.innerHTML = `
    <h1>PARI API</h1>
    <p class="lede">
      The same weights this page runs in your browser are also served from this deployment's own
      <code>/api</code> function, so scripts and other apps can call PARI over HTTP. Keys are created here and
      enforced by the function: they are stored as salted SHA-256 hashes, can be revoked at any time, and are
      rate-limited per day.
    </p>

    <div class="panel" id="api-status-panel">
      <div class="kv">
        <dt>Base URL</dt>
        <dd><code id="api-base">${escapeHtml(base)}</code>
          <button class="btn btn-ghost btn-sm" id="api-copy-base" type="button">Copy</button></dd>
        <dt>Status</dt>
        <dd id="api-health"><span class="pill warn">checking…</span></dd>
        <dt>Model</dt>
        <dd id="api-model">${props.card ? escapeHtml(`${props.card.name} ${props.card.version} · ${props.card.parameters.toLocaleString('en-US')} parameters`) : 'load the model to see its card'}</dd>
      </div>
      <p class="stat-note">
        The base URL follows whatever origin serves this page, so these instructions stay correct on a preview
        domain, the production domain or a custom domain. No URL is hardcoded.
      </p>
    </div>

    <h2>Create a key</h2>
    <div class="panel">
      <div class="field">
        <label for="api-label">Label</label>
        <input id="api-label" type="text" placeholder="laptop script" maxlength="60" />
      </div>
      <div class="row">
        <button class="btn btn-primary" id="api-create" type="button">Create API key</button>
        <span class="stat-note" id="api-create-note"></span>
      </div>
      <div id="api-created"></div>
    </div>

    <h2>Your keys</h2>
    <div class="panel">
      <div id="api-keys"></div>
      <p class="stat-note">
        Keys are listed from this browser's storage. The function keeps only a hash, so a key that is lost cannot be
        recovered — revoke it and create another. Revocation takes effect on the next request.
      </p>
    </div>

    <h2>Test the endpoint</h2>
    <div class="panel">
      <div class="field">
        <label for="api-test-prompt">Prompt</label>
        <input id="api-test-prompt" type="text" value="What is 47 * 12?" />
      </div>
      <div class="row">
        <button class="btn btn-primary" id="api-test" type="button">Send request</button>
        <span class="stat-note">Uses the newest key that has not been revoked.</span>
      </div>
      <pre class="code-block" id="api-test-out" hidden><code></code></pre>
    </div>

    <h2>Endpoints</h2>
    <div class="panel">
      <table class="table">
        <thead><tr><th>Method</th><th>Path</th><th>Auth</th><th>Purpose</th></tr></thead>
        <tbody>
          <tr><td>GET</td><td><code>/api/health</code></td><td>none</td><td>Model, runtime and key-store status</td></tr>
          <tr><td>POST</td><td><code>/api/keys</code></td><td>none</td><td>Create a key (the secret is returned once)</td></tr>
          <tr><td>GET</td><td><code>/api/keys</code></td><td>Bearer</td><td>The presented key's metadata and usage</td></tr>
          <tr><td>POST</td><td><code>/api/keys/revoke</code></td><td>Bearer</td><td>Revoke the presented key</td></tr>
          <tr><td>POST</td><td><code>/api/chat/completions</code></td><td>Bearer</td><td>Chat completion from PARI's weights</td></tr>
        </tbody>
      </table>
      <p class="stat-note">
        Request body: <code>{ "messages": [{ "role": "user", "content": "…" }], "max_tokens": 120 }</code>. Optional
        fields: <code>temperature</code>, <code>top_p</code>, <code>top_k</code>, <code>repetition_penalty</code>,
        <code>mode</code> (<code>qa</code> or <code>continuation</code>).
      </p>
    </div>

    <h2>Integration snippets</h2>
    <div class="panel" id="api-snippets"></div>

    <h2>Honest limits</h2>
    <div class="panel">
      <ul>
        <li>The function runs the same ONNX graph on ONNX Runtime WebAssembly. The first call after a cold start
          loads the weights, so it is slower than the next one.</li>
        <li>This is a small model. It writes short text and answers simple questions; it is not an instruction-tuned
          assistant and it will state things that are false. Check anything that matters.</li>
        <li>Retrieval is a browser feature. The hosted API answers from the model alone unless you send context in
          the prompt yourself.</li>
        <li>Keys are enforced server-side; the daily limit is counted per key. If a deployment cannot persist the key
          store, <code>/api/health</code> says so instead of pretending.</li>
      </ul>
    </div>`;

  const healthNode = page.querySelector<HTMLElement>('#api-health');
  const modelNode = page.querySelector<HTMLElement>('#api-model');
  const createdNode = page.querySelector<HTMLElement>('#api-created');
  const keysNode = page.querySelector<HTMLElement>('#api-keys');
  const snippetsNode = page.querySelector<HTMLElement>('#api-snippets');

  const withAuth = (key: string) => ({ Authorization: `Bearer ${key}` });

  const renderKeys = (): void => {
    if (!keysNode) return;
    const current = loadKeys();
    if (!current.length) {
      keysNode.innerHTML = '<p class="stat-note">No keys created in this browser yet.</p>';
      return;
    }
    keysNode.innerHTML = `<table class="table">
      <thead><tr><th>Label</th><th>Key</th><th>Created</th><th>State</th><th></th></tr></thead>
      <tbody>${current
        .map(
          (k) => `<tr>
            <td>${escapeHtml(k.label)}</td>
            <td><code>${escapeHtml(k.prefix)}…</code></td>
            <td>${escapeHtml(new Date(k.created_at).toLocaleString())}</td>
            <td><span class="pill ${k.revoked_at ? 'err' : 'ok'}">${k.revoked_at ? 'revoked' : 'active'}</span></td>
            <td>${k.revoked_at ? '' : `<button class="btn btn-danger btn-sm" data-revoke="${escapeHtml(k.id)}" type="button">Revoke</button>`}</td>
          </tr>`,
        )
        .join('')}</tbody>
    </table>`;
    keysNode.querySelectorAll<HTMLButtonElement>('[data-revoke]').forEach((button) => {
      button.addEventListener('click', async () => {
        const record = loadKeys().find((k) => k.id === button.dataset.revoke);
        if (!record) return;
        button.disabled = true;
        try {
          const res = await request<{ revoked?: boolean; error?: { message: string } }>('/keys/revoke', {
            method: 'POST',
            headers: withAuth(record.key),
          });
          if (res.status === 200) {
            const next = loadKeys().map((k) =>
              k.id === record.id ? { ...k, revoked_at: new Date().toISOString() } : k,
            );
            saveKeys(next);
            renderKeys();
          } else {
            button.disabled = false;
            alert(res.body?.error?.message ?? `Revocation failed (HTTP ${res.status}).`);
          }
        } catch (error) {
          button.disabled = false;
          alert(`Revocation failed: ${error instanceof Error ? error.message : String(error)}`);
        }
      });
    });
    renderSnippets();
  };

  const renderSnippets = (): void => {
    if (!snippetsNode) return;
    const active = loadKeys().find((k) => !k.revoked_at);
    const key = active?.key ?? 'pari_sk_your_key_here';
    snippetsNode.innerHTML = snippet(base, key)
      .map(
        (s) => `<h3 style="margin:18px 0 8px;font-size:13px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)">${escapeHtml(
          s.label,
        )}</h3>
        <div class="code-block"><button class="code-copy" type="button">Copy</button><pre><code>${escapeHtml(
          s.code,
        )}</code></pre></div>`,
      )
      .join('');
    snippetsNode.querySelectorAll<HTMLButtonElement>('.code-copy').forEach((button, index) => {
      button.addEventListener('click', () => {
        const code = snippet(base, key)[index]?.code ?? '';
        void navigator.clipboard.writeText(code).then(() => {
          button.textContent = 'Copied';
          window.setTimeout(() => (button.textContent = 'Copy'), 1400);
        });
      });
    });
  };

  // Health probe: tells the truth about whether /api exists on this origin.
  void (async () => {
    try {
      const res = await request<{
        ok?: boolean;
        model?: { id?: string; parameters?: number; quantization?: string; error?: string; runtime?: string };
        key_store?: string;
        error?: { message?: string };
      }>('/health');
      if (!healthNode) return;
      if (res.status === 200 && res.body?.ok) {
        healthNode.innerHTML = `<span class="pill ok">online</span> <span class="stat-note">key store: ${escapeHtml(
          res.body.key_store ?? 'unknown',
        )} · ${escapeHtml(res.body.model?.runtime ?? 'onnxruntime-web')}</span>`;
        if (modelNode && res.body.model?.id) {
          modelNode.textContent = `${res.body.model.id} · ${(res.body.model.parameters ?? 0).toLocaleString(
            'en-US',
          )} parameters · ${res.body.model.quantization ?? 'float32'}`;
        }
      } else if (res.status === 404) {
        healthNode.innerHTML =
          '<span class="pill warn">not deployed</span> <span class="stat-note">This build is served as static files only, so <code>/api</code> is not running here. Deploy to Netlify (or run <code>netlify dev</code>) to use the hosted API.</span>';
      } else {
        healthNode.innerHTML = `<span class="pill err">error</span> <span class="stat-note">${escapeHtml(
          res.body?.model?.error ?? res.body?.error?.message ?? `HTTP ${res.status}`,
        )}</span>`;
      }
    } catch (error) {
      if (healthNode) {
        healthNode.innerHTML = `<span class="pill err">unreachable</span> <span class="stat-note">${escapeHtml(
          error instanceof Error ? error.message : String(error),
        )}</span>`;
      }
    }
  })();

  page.querySelector('#api-copy-base')?.addEventListener('click', () => {
    void navigator.clipboard.writeText(base);
  });

  page.querySelector('#api-create')?.addEventListener('click', async () => {
    const labelInput = page.querySelector<HTMLInputElement>('#api-label');
    const button = page.querySelector<HTMLButtonElement>('#api-create');
    const note = page.querySelector<HTMLElement>('#api-create-note');
    if (!button) return;
    button.disabled = true;
    if (note) note.textContent = 'Creating…';
    try {
      const res = await request<StoredKey & { key: string; error?: { message: string }; usage?: { curl: string } }>(
        '/keys',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label: labelInput?.value.trim() || 'default' }),
        },
      );
      if (res.status !== 201) {
        if (note) note.textContent = res.body?.error?.message ?? `Failed (HTTP ${res.status}).`;
        button.disabled = false;
        return;
      }
      const record: StoredKey = {
        id: res.body.id,
        label: res.body.label,
        prefix: res.body.prefix,
        key: res.body.key,
        created_at: res.body.created_at,
        revoked_at: null,
      };
      saveKeys([record, ...loadKeys()]);
      if (note) note.textContent = 'Created.';
      if (createdNode) {
        createdNode.innerHTML = `<div class="notice"><strong>Your key — shown once.</strong>
          <div class="field" style="margin-top:8px">
            <input id="api-new-key" type="text" readonly value="${escapeHtml(record.key)}" />
          </div>
          <button class="btn btn-ghost btn-sm" id="api-copy-key" type="button">Copy key</button>
          <p class="stat-note">Only a salted hash is stored on the server, so this string cannot be shown again.</p>
        </div>`;
        createdNode.querySelector('#api-copy-key')?.addEventListener('click', () => {
          void navigator.clipboard.writeText(record.key);
        });
      }
      if (labelInput) labelInput.value = '';
      renderKeys();
    } catch (error) {
      if (note) note.textContent = error instanceof Error ? error.message : String(error);
    } finally {
      button.disabled = false;
    }
  });

  page.querySelector('#api-test')?.addEventListener('click', async () => {
    const out = page.querySelector<HTMLElement>('#api-test-out');
    const promptInput = page.querySelector<HTMLInputElement>('#api-test-prompt');
    const active = loadKeys().find((k) => !k.revoked_at);
    if (!out) return;
    out.hidden = false;
    const code = out.querySelector('code');
    if (code) code.textContent = active ? 'Sending…' : 'Create a key first.';
    if (!active) return;
    try {
      const started = performance.now();
      const res = await request<unknown>('/chat/completions', {
        method: 'POST',
        headers: { ...withAuth(active.key), 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: [{ role: 'user', content: promptInput?.value || 'Hello' }],
          max_tokens: 60,
        }),
      });
      const elapsed = ((performance.now() - started) / 1000).toFixed(2);
      if (code) code.textContent = `HTTP ${res.status} in ${elapsed}s\n\n${JSON.stringify(res.body, null, 2)}`;
    } catch (error) {
      if (code) code.textContent = `Request failed: ${error instanceof Error ? error.message : String(error)}`;
    }
  });

  renderKeys();
  return page;
}
