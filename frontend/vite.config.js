import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api':        'http://localhost:8000',
      '/video_feed': 'http://localhost:8000',
    }
  },
  build: {
    outDir: 'dist',
  }
})
