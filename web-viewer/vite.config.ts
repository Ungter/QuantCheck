import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Standalone evidence viewer. It imports the recorded report JSON from the repo's docs/ tree,
// so the dev server may read files above web-viewer/.
export default defineConfig({
  plugins: [react()],
  base: './',
  server: { fs: { allow: ['..'] } },
  // The dev-only WebGPU spike page imports transformers.js lazily; pre-bundle it so the dev server
  // does not reload the page mid-run when the dependency is first discovered.
  optimizeDeps: { include: ['@huggingface/transformers'] },
  // The spike page is built as a second entry so the Playwright driver can run against
  // `npm run build && npm run preview` (no dev-server reloads mid-run).
  build: {
    outDir: 'dist',
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL('./index.html', import.meta.url)),
        spike: fileURLToPath(new URL('./spike/index.html', import.meta.url)),
      },
    },
  },
  test: { include: ['src/**/*.test.ts'] },
})
