import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from 'react'

export type Theme = 'light' | 'dark'

const STORAGE_KEY = 'ba-theme'

function readStored(): Theme | null {
  try {
    const v = localStorage.getItem(STORAGE_KEY)
    if (v === 'light' || v === 'dark') return v
  } catch {
    /* ignore */
  }
  return null
}

function systemTheme(): Theme {
  if (typeof window === 'undefined') return 'light'
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function resolveInitialTheme(): Theme {
  return readStored() ?? systemTheme()
}

export function applyTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme
}

type ThemeContextValue = {
  theme: Theme
  setTheme: (t: Theme) => void
  toggleTheme: () => void
}

const ThemeContext = createContext<ThemeContextValue | null>(null)

function subscribeTheme(onStoreChange: () => void) {
  const onStorage = (e: StorageEvent) => {
    if (e.key === STORAGE_KEY) onStoreChange()
  }
  window.addEventListener('storage', onStorage)
  return () => window.removeEventListener('storage', onStorage)
}

function getThemeSnapshot(): Theme {
  const attr = document.documentElement.dataset.theme
  if (attr === 'light' || attr === 'dark') return attr
  return resolveInitialTheme()
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => {
    if (typeof document !== 'undefined') {
      const attr = document.documentElement.dataset.theme
      if (attr === 'light' || attr === 'dark') return attr
    }
    return resolveInitialTheme()
  })

  // Stay in sync if another tab changes theme.
  const external = useSyncExternalStore(subscribeTheme, getThemeSnapshot, () => 'light')
  useEffect(() => {
    if ((external === 'light' || external === 'dark') && external !== theme) {
      setThemeState(external)
    }
  }, [external, theme])

  const setTheme = useCallback((t: Theme) => {
    setThemeState(t)
    applyTheme(t)
    try {
      localStorage.setItem(STORAGE_KEY, t)
    } catch {
      /* ignore */
    }
  }, [])

  const toggleTheme = useCallback(() => {
    setTheme(theme === 'dark' ? 'light' : 'dark')
  }, [setTheme, theme])

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

  const value = useMemo(() => ({ theme, setTheme, toggleTheme }), [theme, setTheme, toggleTheme])

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext)
  if (!ctx) throw new Error('useTheme must be used within ThemeProvider')
  return ctx
}

/** Read live CSS custom properties for chart libraries that need concrete colors. */
export function useChartTheme() {
  const { theme } = useTheme()
  return useMemo(() => {
    const cs = getComputedStyle(document.documentElement)
    const get = (name: string, fallback: string) => {
      const v = cs.getPropertyValue(name).trim()
      return v || fallback
    }
    return {
      theme,
      ink: get('--chart-ink', theme === 'dark' ? '#e8e2d6' : '#161b22'),
      inkSoft: get('--chart-ink-soft', theme === 'dark' ? '#c9c2b4' : '#3a4450'),
      muted: get('--chart-muted', theme === 'dark' ? '#8b93a0' : '#6b7582'),
      accent: get('--chart-accent', '#3d8b7a'),
      paper: get('--chart-paper', theme === 'dark' ? '#1a1f28' : '#f4f6f8'),
      grid: get('--chart-grid', theme === 'dark' ? 'rgba(232,226,214,0.1)' : 'rgba(22,27,34,0.08)'),
      line: get('--chart-line', theme === 'dark' ? 'rgba(232,226,214,0.16)' : 'rgba(22,27,34,0.12)'),
      danger: get('--danger', '#c45c4a'),
      secondary: get('--chart-secondary', theme === 'dark' ? '#c4a35a' : '#7a6a45'),
      tertiary: get('--chart-tertiary', theme === 'dark' ? '#6b8cae' : '#3d6a8a'),
    }
  }, [theme])
}
