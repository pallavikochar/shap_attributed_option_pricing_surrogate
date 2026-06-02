/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: { sans: ['Inter', 'system-ui', 'sans-serif'] },
      colors: {
        brand: { DEFAULT: '#2563eb', light: '#eff6ff', dark: '#1d4ed8' },
        positive: '#16a34a',
        negative: '#dc2626',
      },
    },
  },
  plugins: [],
}
