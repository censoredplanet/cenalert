export default {
  title: 'CenAlert',
  root: 'src',
  style: 'styles/base.css',
  // No third-party font requests: the page self-hosts IBM Plex Sans.
  globalStylesheets: [],
  // Apply a saved light/dark choice before the page draws (see the navbar
  // toggle in index.md); without one, the page follows the system setting.
  head: `<script>try{const t=localStorage.getItem("cenalert-theme");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch{}</script>`,
  sidebar: false,
  toc: false,
  pager: false,
  footer:
    '<div class="cp-footer"><span>CenAlert is a project of <a href="https://censoredplanet.org" target="_blank" rel="noopener noreferrer">Censored Planet</a> at the University of Michigan.</span><span class="cp-footer-links"><a href="https://censoredplanet.org/papers/cenalert.pdf" target="_blank" rel="noopener noreferrer">Paper</a><a href="https://github.com/censoredplanet/cenalert" target="_blank" rel="noopener noreferrer">GitHub</a><span>GPL-3.0 license</span></span></div>',
};
