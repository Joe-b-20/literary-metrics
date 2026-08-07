import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import AppShell from './components/layout/AppShell'
import BookPage from './pages/BookPage'
import ComparePage from './pages/ComparePage'
import CorpusPage from './pages/CorpusPage'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppShell />}>
          <Route path="/" element={<Navigate to="/corpus" replace />} />
          <Route path="/corpus" element={<CorpusPage />} />
          <Route path="/book/:bookId" element={<BookPage />} />
          <Route path="/compare" element={<ComparePage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
