export function initThemeToggle(
  toggleBtn: HTMLButtonElement,
  iconEl: HTMLElement,
  labelEl: HTMLElement
): void {
  const sync = () => {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    iconEl.textContent = isDark ? '☀' : '☾';
    labelEl.textContent = isDark ? 'Light' : 'Dark';
  };

  toggleBtn.addEventListener('click', () => {
    const next =
      document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('bds-theme', next);
    sync();
  });

  sync();
}
