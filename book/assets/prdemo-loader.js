// Mounts every <div class="pr-demo" data-demo="<chapter>/<name>"></div> on the page:
// imports book/demos/<chapter>/<name>.js and calls its mount(el, PR) with the prdemo library.
//
// The page includes this loader as prdemo-loader.js?v=<build version> (the git commit, see book/theme/main.html).
// The library and the demos are imported with the same ?v=, so a browser never combines a cached old library
// with new demos after an update (GitHub Pages lets browsers cache files for 10 minutes).
const version = new URL(import.meta.url).searchParams.get('v') || 'dev';
const v = (url) => { const u = new URL(url, import.meta.url); u.searchParams.set('v', version); return u.href; };
const base = new URL('../demos/', import.meta.url);

async function mountAll() {
  const PR = await import(v('./prdemo.js'));
  for (const el of document.querySelectorAll('.pr-demo[data-demo]:not(.pr-demo-ready)')) {
    const name = el.dataset.demo;
    try {
      const mod = await import(v(new URL(name + '.js', base).href));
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
