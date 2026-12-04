import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// base './' makes every asset URL relative, so dist/ opens from any sub-path
// (GitHub Pages project sites, a folder on a drive, a zip a professor unpacks).
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
})
