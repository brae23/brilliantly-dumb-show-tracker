(function () {
  const stored = localStorage.getItem('bds-theme');
  const prefersDark =
    window.matchMedia &&
    window.matchMedia('(prefers-color-scheme: dark)').matches;
  const theme =
    stored === 'dark' || stored === 'light'
      ? stored
      : prefersDark
        ? 'dark'
        : 'light';
  document.documentElement.setAttribute('data-theme', theme);
})();
