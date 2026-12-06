// Mounts every <div class="pr-demo" data-demo="<chapter>/<name>"></div> on the page:
// imports book/demos/<chapter>/<name>.js and calls its mount(el, PR) with the prdemo library.
import * as PR from './prdemo.js';

const base = new URL('../demos/', import.meta.url);

async function mountAll() {
  for (const el of document.querySelectorAll('.pr-demo[data-demo]:not(.pr-demo-ready)')) {
    const name = el.dataset.demo;
    try {
      const mod = await import(new URL(name + '.js', base).href);
      await mod.mount(el, PR);
    } catch (err) {
      el.classList.add('pr-demo-error');
      el.textContent = `Demo "${name}" could not be loaded: ${err.message}`;
      console.error(err);
    }
  }
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountAll);
else mountAll();
