import type { BookDetail, CorpusIndex, Similarities } from './types'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    throw new Error(`Request failed (${response.status}): ${url}`)
  }
  try {
    return (await response.json()) as T
  } catch {
    throw new Error(`Invalid JSON from ${url}`)
  }
}

export function fetchData<T>(path: string, init?: RequestInit): Promise<T> {
  const normalized = path.startsWith('/') ? path : `/${path}`
  return fetchJson<T>(`/data${normalized}`, init)
}

export function fetchCorpusIndex(): Promise<CorpusIndex> {
  return fetchData<CorpusIndex>('/corpus/index.json')
}

export function fetchSimilarities(): Promise<Similarities> {
  return fetchData<Similarities>('/corpus/similarities.json')
}

export function fetchBook(bookId: string): Promise<BookDetail> {
  if (!bookId) {
    return Promise.reject(new Error('Missing book id'))
  }
  return fetchData<BookDetail>(`/books/${encodeURIComponent(bookId)}.json`)
}
