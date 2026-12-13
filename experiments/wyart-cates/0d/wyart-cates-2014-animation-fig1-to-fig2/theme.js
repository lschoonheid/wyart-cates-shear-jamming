// ---- Dark theme: dark is the default. A button at the bottom left switches between dark and light.
// The browser keeps the choice (localStorage key "wyart-cates-theme").
// This script runs in <head>, so the page shows the correct theme at once.
(function () {
  'use strict';
  const KEY = 'wyart-cates-theme';
  let theme = 'dark';
  try { if (localStorage.getItem(KEY) === 'light') theme = 'light'; } catch (e) { /* storage missing or blocked */ }
  const root = document.documentElement;
  root.dataset.theme = theme;

  const label = () => (theme === 'dark' ? '☀ Light' : '☾ Dark');
  document.addEventListener('DOMContentLoaded', () => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'th-btn';
    btn.title = 'Switch between the dark and the light theme';
    btn.textContent = label();
    btn.addEventListener('click', () => {
      theme = theme === 'dark' ? 'light' : 'dark';
      root.dataset.theme = theme;
      btn.textContent = label();
      try { localStorage.setItem(KEY, theme); } catch (e) { /* not kept */ }
    });
    document.body.append(btn);
  });
})();
