import './styles.css';
import { PariApp } from './app';

const app = new PariApp();
app.init().catch((error: unknown) => {
  console.error('[pari] fatal init error', error);
  const messages = document.getElementById('messages');
  if (messages) {
    messages.innerHTML = `<div class="empty-state"><h1>PARI could not start</h1><p>${String(
      error instanceof Error ? error.message : error,
    )}</p></div>`;
  }
});

declare global {
  interface Window {
    pari?: PariApp;
  }
}
window.pari = app;
