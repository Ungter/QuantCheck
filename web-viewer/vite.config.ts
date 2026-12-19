import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Standalone evidence viewer. It imports the recorded report JSON from the repo's docs/ tree,
// so the dev server may read files above web-viewer/.
export default defineConfig({
  plugins: [react()],
  base: './',
  server: { fs: { allow: ['..'] } },
  build: { outDir: 'dist' },
  test: { include: ['src/**/*.test.ts'] },
})
