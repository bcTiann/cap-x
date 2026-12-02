import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../capx/web/dist',
    emptyOutDir: true,
    rollupOptions: { input: { interactive: 'index.html', dashboard: 'preview.html' } },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8200',
        changeOrigin: true,
      },
      '/viser-proxy': {
        target: 'http://127.0.0.1:8200',
        changeOrigin: true,
        ws: true,
      },
      '/ws': {
        target: 'ws://127.0.0.1:8200',
        ws: true,
      },
    },
  },
})
