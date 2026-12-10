/**
 * Knowledge view.
 *
 * Makes the retrieval pipeline inspectable: search the index, read the ranking
 * scores, add your own documents (stored locally) and see where each shipped
 * passage came from. It is deliberately explicit that retrieval is not training.
 */

import type { KnowledgeBase, SearchHit } from '../knowledge/index';
import { el, escapeHtml, formatNumber, toast } from './dom';

export interface KnowledgeViewProps {
  knowledge: KnowledgeBase;
  onChanged: () => void;
}

function resultsHtml(hits: SearchHit[]): string {
  if (!hits.length) {
    return '<p class="stat-note">No passages matched. Try different words, retrieval is lexical (BM25), not semantic embeddings.</p>';
  }
  return hits
    .map(
      (hit) => `<div class="panel">
        <div class="msg-tools" style="margin-bottom:6px">
          <strong style="color:var(--text)">${escapeHtml(hit.doc.title)}</strong>
          <span class="sep">·</span>
          <span>score ${hit.score.toFixed(2)}</span>
          <span class="sep">·</span>
          <span>${Math.round(hit.coverage * 100)}% query coverage</span>
          <span class="sep">·</span>
          <span>${escapeHtml(hit.doc.license ?? 'unknown licence')}</span>
        </div>
        <p style="margin:0 0 8px">${escapeHtml(hit.snippet)}</p>
        <div class="msg-tools">
          <span>${escapeHtml(hit.doc.source)}</span>
          ${hit.doc.url ? `<a href="${escapeHtml(hit.doc.url)}" target="_blank" rel="noopener noreferrer">source ↗</a>` : ''}
          <span class="sep">·</span>
          <span>matched: ${escapeHtml(hit.matchedTerms.slice(0, 6).join(', '))}</span>
        </div>
      </div>`,
    )
    .join('');
}

export function renderKnowledgeView(props: KnowledgeViewProps): HTMLElement {
  const { knowledge } = props;
  const page = el('div', { class: 'page' });

  page.innerHTML = `
    <h1>Knowledge</h1>
    <p class="lede">
      PARI retrieves passages, ranks them, and supplies the best matches to its neural model as prompt context.
      Retrieval is not training: adding a document here changes what the model can <em>read</em>, never its weights.
    </p>

    <div class="stat-grid">
      <div class="stat"><div class="stat-label">Passages</div><div class="stat-value">${formatNumber(
        knowledge.chunkCount,
      )}</div><div class="stat-note real">shipped ${formatNumber(knowledge.builtInCount)} · yours ${formatNumber(
        knowledge.userCount,
      )}</div></div>
      <div class="stat"><div class="stat-label">Status</div><div class="stat-value">${
        knowledge.loadError ? 'Error' : knowledge.ready ? 'Ready' : 'Loading'
      }</div><div class="stat-note ${knowledge.loadError ? '' : 'real'}">${
        knowledge.loadError ? escapeHtml(knowledge.loadError) : 'BM25 index built in this browser'
      }</div></div>
      <div class="stat"><div class="stat-label">Index build</div><div class="stat-value">${
        knowledge.indexBuildMs ? `${(knowledge.indexBuildMs / 1000).toFixed(2)}s` : 'none'
      }</div><div class="stat-note estimate">includes download time</div></div>
      <div class="stat"><div class="stat-label">Index version</div><div class="stat-value">${
        knowledge.manifest?.version ?? 'none'
      }</div><div class="stat-note">${escapeHtml(knowledge.manifest?.built_at?.slice(0, 10) ?? 'not built')}</div></div>
    </div>

    <h2>Sources</h2>
    <div class="panel">
      ${
        knowledge.manifest?.sources?.length
          ? `<table class="table"><thead><tr><th>Dataset</th><th>Licence</th><th>Passages</th><th>Link</th></tr></thead><tbody>${knowledge.manifest.sources
              .map(
                (s) =>
                  `<tr><td>${escapeHtml(s.id)}</td><td>${escapeHtml(s.license)}</td><td>${formatNumber(
                    s.docs,
                  )}</td><td><a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">source ↗</a></td></tr>`,
              )
              .join('')}</tbody></table>`
          : '<p class="stat-note">Manifest not loaded.</p>'
      }
      <p class="stat-note">${escapeHtml(knowledge.manifest?.note ?? '')}</p>
    </div>

    <h2>Search the index</h2>
    <div class="panel">
      <form id="kb-search" class="row" style="align-items:flex-end">
        <div class="field" style="flex:3 1 240px;margin-bottom:0">
          <label for="kb-query">Query</label>
          <input id="kb-query" type="text" placeholder="what is photosynthesis" />
        </div>
        <div class="field" style="flex:0 0 110px;margin-bottom:0">
          <label for="kb-top">Passages</label>
          <input id="kb-top" type="number" min="1" max="8" value="4" />
        </div>
        <button class="btn btn-primary" type="submit" style="flex:0 0 auto">Search</button>
      </form>
      <div id="kb-results" style="margin-top:12px"></div>
    </div>

    <h2>Add knowledge</h2>
    <div class="panel">
      <form id="kb-add">
        <div class="row">
          <div class="field" style="flex:2 1 220px">
            <label for="kb-title">Title</label>
            <input id="kb-title" type="text" placeholder="Internal notes" required />
          </div>
          <div class="field" style="flex:2 1 220px">
            <label for="kb-url">Source URL (optional)</label>
            <input id="kb-url" type="url" placeholder="https://example.org/article" />
          </div>
        </div>
        <div class="field">
          <label for="kb-text">Text</label>
          <textarea id="kb-text" rows="5" placeholder="Paste the passage you want PARI to be able to retrieve." required></textarea>
          <span class="hint">Stored only in this browser (IndexedDB). It can be removed at any time.</span>
        </div>
        <button class="btn btn-primary" type="submit">Add to knowledge index</button>
      </form>
      <div id="kb-user-docs" style="margin-top:14px"></div>
    </div>

    <h2>Rebuilding the shipped index</h2>
    <div class="panel">
      <p class="stat-note" style="margin-top:0">The shipped passages are generated offline and committed as static JSON:</p>
      <pre style="overflow-x:auto;font-family:var(--mono);font-size:12px"><code>python knowledge/build_knowledge.py --max-articles 2200 --max-chunks 3500</code></pre>
      <p class="stat-note">Retrieval ranking is BM25 with title and phrase boosts plus query coverage filtering. There is no
      neural embedding model and no paid search API, so the ranking is fully inspectable, and labelled as lexical, not semantic.</p>
    </div>`;

  const searchForm = page.querySelector<HTMLFormElement>('#kb-search')!;
  const results = page.querySelector<HTMLDivElement>('#kb-results')!;
  searchForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const query = page.querySelector<HTMLInputElement>('#kb-query')!.value;
    const top = Number(page.querySelector<HTMLInputElement>('#kb-top')!.value) || 4;
    results.innerHTML = resultsHtml(knowledge.search(query, top));
  });

  const addForm = page.querySelector<HTMLFormElement>('#kb-add')!;
  addForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const title = page.querySelector<HTMLInputElement>('#kb-title')!.value;
    const text = page.querySelector<HTMLTextAreaElement>('#kb-text')!.value;
    const url = page.querySelector<HTMLInputElement>('#kb-url')!.value;
    try {
      await knowledge.addDocument({ title, text, url });
      toast('Document added to the local knowledge index');
      props.onChanged();
    } catch (error) {
      toast(error instanceof Error ? error.message : String(error));
    }
  });

  const userDocs = page.querySelector<HTMLDivElement>('#kb-user-docs')!;
  const userList = knowledge.docs.filter((doc) => doc.id.startsWith('user-'));
  if (!userList.length) {
    userDocs.innerHTML = '<p class="stat-note">You have not added any documents yet.</p>';
  } else {
    userDocs.innerHTML = `<table class="table"><thead><tr><th>Title</th><th>Source</th><th>Added</th><th></th></tr></thead><tbody>${userList
      .map(
        (doc) =>
          `<tr><td>${escapeHtml(doc.title)}</td><td>${escapeHtml(doc.source)}</td><td>${new Date(
            doc.addedAt ?? 0,
          ).toLocaleString()}</td><td><button class="btn btn-ghost btn-sm" data-remove="${escapeHtml(
            doc.id,
          )}" type="button">Delete</button></td></tr>`,
      )
      .join('')}</tbody></table>`;
    userDocs.querySelectorAll<HTMLButtonElement>('[data-remove]').forEach((button) => {
      button.addEventListener('click', async () => {
        await knowledge.removeUserDocument(button.dataset.remove!);
        toast('Document removed');
        props.onChanged();
      });
    });
  }

  return page;
}
