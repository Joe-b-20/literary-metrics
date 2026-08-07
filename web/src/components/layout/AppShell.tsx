import { NavLink, Outlet } from 'react-router-dom'
import { useTheme } from '../../lib/theme'

export default function AppShell() {
  const { theme, toggleTheme } = useTheme()

  return (
    <div className="app-shell">
      <header className="app-shell__header">
        <NavLink to="/corpus" className="app-shell__brand" aria-label="Book Analyzer home">
          <span className="app-shell__brand-mark">
            Book <span>Analyzer</span>
          </span>
          <span className="app-shell__brand-sub">Literary instrument</span>
        </NavLink>
        <div className="app-shell__actions">
          <nav className="app-shell__nav" aria-label="Primary">
            <NavLink to="/corpus" className={({ isActive }) => (isActive ? 'active' : undefined)}>
              Library
            </NavLink>
            <NavLink to="/compare" className={({ isActive }) => (isActive ? 'active' : undefined)}>
              Compare
            </NavLink>
          </nav>
          <button
            type="button"
            className="theme-toggle"
            onClick={toggleTheme}
            aria-pressed={theme === 'dark'}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            title={theme === 'dark' ? 'Light mode' : 'Dark mode'}
          >
            {theme === 'dark' ? 'Light' : 'Dark'}
          </button>
        </div>
      </header>
      <main className="app-shell__main" id="main-content">
        <Outlet />
      </main>
    </div>
  )
}
