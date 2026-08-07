import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { ThemeProvider, applyTheme, resolveInitialTheme } from './lib/theme'
import './styles/global.css'

// Avoid flash of wrong theme before React mounts.
applyTheme(resolveInitialTheme())

const root = document.getElementById('root')
if (!root) {
  throw new Error('Root element #root not found')
}

createRoot(root).render(
  <StrictMode>
    <ThemeProvider>
      <App />
    </ThemeProvider>
  </StrictMode>,
)
