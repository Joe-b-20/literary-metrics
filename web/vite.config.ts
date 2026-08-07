import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const projectRoot = path.dirname(fileURLToPath(import.meta.url))
// Resolve relative to the repo root so clones work on any machine.
const outputsRoot = path.resolve(projectRoot, '..', 'outputs')

function outputsMiddleware(
  req: { url?: string },
  res: {
    statusCode: number
    setHeader: (k: string, v: string) => void
    end: (b?: string) => void
  },
  next: () => void,
) {
  const url = req.url?.split('?')[0] ?? ''
  if (!url.startsWith('/outputs/')) {
    next()
    return
  }

  const relative = decodeURIComponent(url.slice('/outputs/'.length))
  const normalized = path.normalize(relative).replace(/^(\.\.(\/|\\|$))+/, '')
  const filePath = path.join(outputsRoot, normalized)

  if (!filePath.startsWith(outputsRoot)) {
    res.statusCode = 403
    res.end('Forbidden')
    return
  }

  fs.stat(filePath, (err: NodeJS.ErrnoException | null, stat: fs.Stats | undefined) => {
    if (err || !stat?.isFile()) {
      next()
      return
    }

    const ext = path.extname(filePath).toLowerCase()
    const mime =
      ext === '.json'
        ? 'application/json'
        : ext === '.html'
          ? 'text/html'
          : ext === '.png'
            ? 'image/png'
            : ext === '.svg'
              ? 'image/svg+xml'
              : 'application/octet-stream'

    res.setHeader('Content-Type', mime)
    fs.createReadStream(filePath).pipe(res as never)
  })
}

function serveOutputsPlugin(): Plugin {
  return {
    name: 'serve-outputs',
    configureServer(server) {
      server.middlewares.use(outputsMiddleware)
    },
    configurePreviewServer(server) {
      server.middlewares.use(outputsMiddleware)
    },
  }
}

export default defineConfig({
  plugins: [react(), serveOutputsPlugin()],
  server: {
    fs: {
      allow: [projectRoot, outputsRoot, path.resolve(projectRoot, '..')],
    },
  },
})
